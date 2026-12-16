//! Comma- and tab-separated files, read in parallel.
//!
//! A file is read a block at a time, and each block is cut into pieces at
//! record ends. The pieces are parsed in parallel while the next block is
//! read, so a file costs its bytes divided over the workers, and memory holds
//! two blocks of text beside the encoded table.

use crate::blocks::{Reads, TableBuilder, table_of_blocks};
use crate::error::DataError;
use crate::load::{projected_headers, resolve_requested_columns, visited_columns};
use crate::table::EncodedDataset;
use crate::text::{TextColumns, encode_text_table};
use csv::{ByteRecord, ReaderBuilder};
use rayon::prelude::*;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::ControlFlow;
use std::path::Path;

/// Text parsed as one task: long enough that starting it costs nothing beside
/// parsing it.
const PIECE_BYTES: usize = 1 << 20;

/// A delimited file whose header row has been read.
pub(crate) struct DelimitedFile<'p> {
    path: &'p Path,
    delimiter: u8,
    headers: Vec<String>,
    /// Where the data rows start, and how many bytes they take.
    body: u64,
    body_bytes: u64,
}

/// Some consecutive records of a file.
struct Records<'b> {
    bytes: &'b [u8],
    delimiter: u8,
    width: usize,
    first_row: usize,
}

impl Records<'_> {
    /// Visit each record with its 1-based data row; returns how many there were.
    fn visit(
        &self,
        mut visit: impl FnMut(usize, &ByteRecord) -> Result<(), DataError>,
    ) -> Result<usize, DataError> {
        let mut reader = ReaderBuilder::new()
            .has_headers(false)
            .flexible(true)
            .delimiter(self.delimiter)
            .from_reader(self.bytes);
        let mut record = ByteRecord::new();
        let mut rows = 0;
        while reader
            .read_byte_record(&mut record)
            .map_err(|error| DataError::ParseError {
                reason: format!("failed reading row {}: {error}", self.first_row + rows),
            })?
        {
            let row = self.first_row + rows;
            if record.len() != self.width {
                return Err(DataError::ParseError {
                    reason: format!(
                        "row width mismatch at row {row}: got {} fields, expected {}",
                        record.len(),
                        self.width
                    ),
                });
            }
            visit(row, &record)?;
            rows += 1;
        }
        Ok(rows)
    }
}

/// The text of one field.
fn field<'r>(
    record: &'r ByteRecord,
    index: usize,
    row: usize,
    name: &str,
) -> Result<&'r str, DataError> {
    std::str::from_utf8(&record[index]).map_err(|error| DataError::ParseError {
        reason: format!("field at row {row}, column '{name}' is not UTF-8 text: {error}"),
    })
}

impl<'p> DelimitedFile<'p> {
    fn open(path: &'p Path, delimiter: u8) -> Result<Self, DataError> {
        let open_error = |error: &dyn std::fmt::Display| DataError::ParseError {
            reason: format!("failed to open '{}': {error}", path.display()),
        };
        let mut reader = ReaderBuilder::new()
            .delimiter(delimiter)
            .from_path(path)
            .map_err(|error| open_error(&error))?;
        let headers: Vec<String> = reader
            .headers()
            .map_err(|error| DataError::ParseError {
                reason: format!("failed to read headers: {error}"),
            })?
            .iter()
            .map(|header| header.trim().to_string())
            .collect();
        if headers.is_empty() {
            return Err(DataError::EmptyInput {
                reason: "file has no headers".to_string(),
            });
        }
        let body = reader.position().byte();
        let file_bytes = std::fs::metadata(path).map_err(|error| open_error(&error))?.len();
        Ok(Self {
            path,
            delimiter,
            headers,
            body,
            body_bytes: file_bytes.saturating_sub(body),
        })
    }

    /// Parse the data rows with `parse`, in parallel, and give the results to
    /// `take` in file order, together with how many bytes of rows they cover.
    ///
    /// `parse` returns how many rows it read. A piece does not know its
    /// position in the file until every piece before it has been counted, so it
    /// numbers its rows from 1; when it fails it is parsed again with its true
    /// first row, and that error names the file's row.
    fn scan<T: Send>(
        &self,
        parse: impl Fn(&Records<'_>) -> Result<(usize, T), DataError> + Sync,
        mut take: impl FnMut(Vec<T>, usize) -> ControlFlow<()>,
    ) -> Result<(), DataError> {
        let read_error = |error: io::Error| DataError::ParseError {
            reason: format!("failed to read '{}': {error}", self.path.display()),
        };
        let mut file = File::open(self.path).map_err(read_error)?;
        file.seek(SeekFrom::Start(self.body)).map_err(read_error)?;
        let mut blocks = BlockReader {
            source: file,
            delimiter: self.delimiter,
            block_bytes: 2 * PIECE_BYTES * rayon::current_num_threads(),
            carry: Vec::new(),
            ended: false,
        };
        let mut rows = 0;
        let mut block = blocks.next().map_err(read_error)?;
        while let Some(current) = block {
            let piece = |k: usize, first_row: usize| {
                let start = if k == 0 { 0 } else { current.ends[k - 1] };
                parse(&Records {
                    bytes: &current.bytes[start..current.ends[k]],
                    delimiter: self.delimiter,
                    width: self.headers.len(),
                    first_row,
                })
            };
            let (parsed, next) = rayon::join(
                || {
                    (0..current.ends.len())
                        .into_par_iter()
                        .map(|k| piece(k, 1))
                        .collect::<Vec<_>>()
                },
                || blocks.next(),
            );
            let mut results = Vec::with_capacity(parsed.len());
            for (k, parsed) in parsed.into_iter().enumerate() {
                let (count, result) = parsed.or_else(|_| piece(k, rows + 1))?;
                rows += count;
                results.push(result);
            }
            if take(results, current.bytes.len()).is_break() {
                return Ok(());
            }
            block = next.map_err(read_error)?;
        }
        if rows == 0 {
            return Err(DataError::EmptyInput {
                reason: "file has no rows".to_string(),
            });
        }
        Ok(())
    }
}

/// Whole records, and where the pieces they are cut into end.
struct Block {
    bytes: Vec<u8>,
    ends: Vec<usize>,
}

/// Reads whole records, about `block_bytes` at a time.
struct BlockReader<R> {
    source: R,
    delimiter: u8,
    block_bytes: usize,
    /// The start of a record whose end has not been read yet.
    carry: Vec<u8>,
    ended: bool,
}

impl<R: Read> BlockReader<R> {
    fn next(&mut self) -> io::Result<Option<Block>> {
        let mut bytes = std::mem::take(&mut self.carry);
        let mut wanted = self.block_bytes;
        loop {
            if !self.ended {
                bytes.reserve(wanted);
                let read = self.source.by_ref().take(wanted as u64).read_to_end(&mut bytes)?;
                self.ended = read < wanted;
            }
            let mut ends = record_ends(&bytes, self.delimiter, PIECE_BYTES);
            let whole = ends.last().copied().unwrap_or(0);
            if self.ended {
                if whole < bytes.len() {
                    ends.push(bytes.len());
                }
                return Ok((!bytes.is_empty()).then_some(Block { bytes, ends }));
            }
            if whole > 0 {
                self.carry = bytes.split_off(whole);
                return Ok(Some(Block { bytes, ends }));
            }
            // One record longer than everything read so far.
            wanted = bytes.len();
        }
    }
}

/// Record ends in `bytes`, which start at a record: the first one at least
/// `piece` bytes past the previous one, each time, and the last one there is.
///
/// A record ends at a newline outside quotes. The quoting rule is the one the
/// record parser applies: a quote opens a field only as its first character,
/// and a doubled quote inside a quoted field is a quote.
fn record_ends(bytes: &[u8], delimiter: u8, piece: usize) -> Vec<usize> {
    let mut ends = Vec::new();
    if !bytes.contains(&b'"') {
        let Some(last) = bytes.iter().rposition(|&byte| byte == b'\n') else {
            return ends;
        };
        let mut from = piece;
        while from < last {
            let rest = &bytes[from..=last];
            let end = from + rest.iter().position(|&byte| byte == b'\n').unwrap_or(rest.len() - 1) + 1;
            ends.push(end);
            from = end + piece;
        }
        if ends.last() != Some(&(last + 1)) {
            ends.push(last + 1);
        }
        return ends;
    }
    #[derive(Clone, Copy, PartialEq)]
    enum At {
        FieldStart,
        Bare,
        Quoted,
        QuoteInQuoted,
    }
    let mut at = At::FieldStart;
    let mut last = 0;
    for (index, &byte) in bytes.iter().enumerate() {
        at = match (at, byte) {
            (At::FieldStart | At::QuoteInQuoted, b'"') => At::Quoted,
            (At::Quoted, b'"') => At::QuoteInQuoted,
            (At::Quoted, _) => At::Quoted,
            (_, b'\n' | b'\r') => At::FieldStart,
            (_, byte) if byte == delimiter => At::FieldStart,
            _ => At::Bare,
        };
        if byte == b'\n' && at == At::FieldStart {
            last = index + 1;
            if last >= ends.last().copied().unwrap_or(0) + piece {
                ends.push(last);
            }
        }
    }
    if last > ends.last().copied().unwrap_or(0) {
        ends.push(last);
    }
    ends
}

/// Load the requested columns of a delimited file; `reads` says how each is
/// read, by name.
pub(crate) fn load_delimited<'s>(
    path: &Path,
    delimiter: u8,
    requested_columns: &[String],
    reads: impl Fn(&str) -> Reads<'s>,
) -> Result<EncodedDataset, DataError> {
    let file = DelimitedFile::open(path, delimiter)?;
    let selected = resolve_requested_columns(&file.headers, requested_columns)?;
    let headers = projected_headers(&file.headers, &selected);
    let reads = headers.iter().map(|name| reads(name)).collect();
    encode_text_table(headers, reads, |columns| {
        let mut table = TableBuilder::new(selected.len());
        file.scan(
            |records| {
                let mut block = columns.new_block();
                let rows = records.visit(|row, record| {
                    columns.push_row(&mut block, row, |j| {
                        field(record, selected[j], row, &file.headers[selected[j]])
                    })
                })?;
                Ok((rows, block))
            },
            |blocks, bytes| {
                let first = table.rows() == 0;
                table.append(blocks);
                if first {
                    // Text in the first block settles which columns are factors
                    // for almost every file, before the rest has been read.
                    if table.columns.iter().any(|column| column.text) {
                        table.complete = false;
                        return ControlFlow::Break(());
                    }
                    let whole = file.body_bytes as f64 / bytes as f64;
                    table.reserve_rows((table.rows() as f64 * whole).ceil() as usize);
                }
                ControlFlow::Continue(())
            },
        )?;
        Ok(table)
    })
}

/// Give the requested columns of a delimited file to `visit`, one read block at a time, with the
/// trimmed cells of `text_column`. `reads` says how each column is read, by name; no kind is inferred.
pub(crate) fn visit_delimited<'s>(
    path: &Path,
    delimiter: u8,
    requested_columns: &[String],
    text_column: Option<&str>,
    reads: impl Fn(&str) -> Result<Reads<'s>, DataError>,
    mut visit: impl FnMut(EncodedDataset, Vec<String>) -> ControlFlow<()>,
) -> Result<(), DataError> {
    let file = DelimitedFile::open(path, delimiter)?;
    let (selected, text) = visited_columns(&file.headers, requested_columns, text_column)?;
    let headers = projected_headers(&file.headers, &selected);
    let reads = headers.iter().map(|name| reads(name)).collect::<Result<Vec<_>, _>>()?;
    let columns = TextColumns::new(&headers, &reads);
    let mut failed = None;
    file.scan(
        |records| {
            let mut block = columns.new_block();
            let mut cells = Vec::new();
            let rows = records.visit(|row, record| {
                if let Some(index) = text {
                    let cell = field(record, index, row, &file.headers[index])?;
                    cells.push(cell.trim().to_string());
                }
                columns.push_row(&mut block, row, |j| {
                    field(record, selected[j], row, &file.headers[selected[j]])
                })
            })?;
            Ok((rows, (rows, block, cells)))
        },
        |pieces, _| {
            let mut rows = 0;
            let mut blocks = Vec::with_capacity(pieces.len());
            let mut cells = Vec::new();
            for (count, block, text) in pieces {
                rows += count;
                blocks.push(block);
                cells.extend(text);
            }
            match table_of_blocks(blocks, rows, &headers, &reads) {
                Ok(table) => visit(table, cells),
                Err(error) => {
                    failed = Some(error);
                    ControlFlow::Break(())
                }
            }
        },
    )?;
    failed.map_or(Ok(()), Err)
}

/// One column's cells, trimmed, as they are written.
pub(crate) fn delimited_column_text(
    path: &Path,
    delimiter: u8,
    column: &str,
) -> Result<Vec<String>, DataError> {
    let file = DelimitedFile::open(path, delimiter)?;
    let index = resolve_requested_columns(&file.headers, &[column.to_string()])?[0];
    let mut cells = Vec::new();
    file.scan(
        |records| {
            let mut cells = Vec::new();
            let rows = records.visit(|row, record| {
                cells.push(field(record, index, row, column)?.trim().to_string());
                Ok(())
            })?;
            Ok((rows, cells))
        },
        |pieces, _| {
            cells.extend(pieces.into_iter().flatten());
            ControlFlow::Continue(())
        },
    )?;
    Ok(cells)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Quoted fields holding delimiters, newlines and doubled quotes; quotes
    /// that do not open a field; every newline convention; a blank line; no
    /// newline at the end.
    const TEXTS: [&str; 3] = [
        "a,1\nb,2\n\nc,3\r\nd,4",
        "\"a\nb\",1\r\n\"say \"\"hi,\n\"\" now\",2\nx\"y\n,3\n \"q\nr\",\"4\"\n",
        "\"\",1\n\"\"\"\",2\n\"a\"b\nc,3\n",
    ];

    fn fields(bytes: &[u8]) -> Vec<Vec<u8>> {
        let mut reader = ReaderBuilder::new()
            .has_headers(false)
            .flexible(true)
            .from_reader(bytes);
        reader
            .byte_records()
            .flat_map(|record| {
                let record = record.expect("parse");
                record.iter().map(<[u8]>::to_vec).collect::<Vec<_>>()
            })
            .collect()
    }

    #[test]
    fn a_text_cut_at_record_ends_parses_as_the_whole_text() {
        for text in TEXTS {
            for piece in 1..text.len() + 1 {
                let mut ends = record_ends(text.as_bytes(), b',', piece);
                ends.push(text.len());
                let mut start = 0;
                let mut cut = Vec::new();
                for end in ends {
                    cut.extend(fields(&text.as_bytes()[start..end]));
                    start = end;
                }
                assert_eq!(cut, fields(text.as_bytes()), "{text:?} cut every {piece} bytes");
            }
        }
    }

    #[test]
    fn a_text_read_in_blocks_is_the_whole_text_in_whole_records() {
        for text in TEXTS {
            for block_bytes in 1..text.len() + 2 {
                let mut blocks = BlockReader {
                    source: text.as_bytes(),
                    delimiter: b',',
                    block_bytes,
                    carry: Vec::new(),
                    ended: false,
                };
                let mut bytes = Vec::new();
                let mut read = Vec::new();
                while let Some(block) = blocks.next().expect("read") {
                    assert_eq!(block.ends.last(), Some(&block.bytes.len()));
                    read.extend(fields(&block.bytes));
                    bytes.extend(block.bytes);
                }
                assert_eq!(bytes, text.as_bytes());
                assert_eq!(read, fields(text.as_bytes()), "{text:?} by {block_bytes} bytes");
            }
        }
    }
}
