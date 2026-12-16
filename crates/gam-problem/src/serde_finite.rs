//! Refuses to save a value that holds a non-finite float.
//!
//! JSON has no NaN and no infinity, and `serde_json` silently writes `null` for them. Such a
//! model then fails to load, with an error that names no field (#2601). This check visits a
//! value through `serde`, as the JSON writer does, so it sees every float that would be
//! written, and it names the first bad one by its path.

use serde::ser::{self, Serialize, Serializer};
use std::fmt::Display;

/// A non-finite float in a value that was to be saved.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("{} must be finite, got {value}", if .path.is_empty() { "value" } else { .path.as_str() })]
pub struct NonFiniteFloat {
    /// Where it is, such as `payload.fit_result.blocks[3].edf`. Empty when the value is
    /// itself a float.
    pub path: String,
    pub value: f64,
}

/// Fails on the first NaN or infinity that serializing `value` would write.
pub fn ensure_serialized_floats_are_finite<T>(value: &T) -> Result<(), NonFiniteFloat>
where
    T: Serialize + ?Sized,
{
    match value.serialize(Check) {
        Err(Stop::NonFinite(mut found)) => {
            if found.path.starts_with('.') {
                found.path.remove(0);
            }
            Err(found)
        }
        // A value that refuses to be serialized also refuses the writer, which reports it.
        Ok(()) | Err(Stop::Custom(_)) => Ok(()),
    }
}

type Visit = Result<(), Stop>;

#[derive(Debug, thiserror::Error)]
enum Stop {
    #[error("{0}")]
    NonFinite(NonFiniteFloat),
    #[error("{0}")]
    Custom(String),
}

impl Stop {
    /// The same stop, seen from one level further out.
    fn under(self, step: impl Display) -> Self {
        match self {
            Self::NonFinite(found) => Self::NonFinite(NonFiniteFloat {
                path: format!("{step}{}", found.path),
                value: found.value,
            }),
            Self::Custom(_) => self,
        }
    }
}

impl ser::Error for Stop {
    fn custom<T: Display>(message: T) -> Self {
        Self::Custom(message.to_string())
    }
}

struct Check;

macro_rules! accept {
    ($($method:ident($($argument:ty),*))*) => {$(
        fn $method(self, $(_: $argument),*) -> Visit {
            Ok(())
        }
    )*};
}

macro_rules! open {
    ($($method:ident($($argument:ty),*))*) => {$(
        fn $method(self, $(_: $argument),*) -> Result<Inside, Stop> {
            Ok(Inside::default())
        }
    )*};
}

impl Serializer for Check {
    type Ok = ();
    type Error = Stop;
    type SerializeSeq = Inside;
    type SerializeTuple = Inside;
    type SerializeTupleStruct = Inside;
    type SerializeTupleVariant = Inside;
    type SerializeMap = Inside;
    type SerializeStruct = Inside;
    type SerializeStructVariant = Inside;

    fn serialize_f64(self, value: f64) -> Visit {
        if value.is_finite() {
            return Ok(());
        }
        Err(Stop::NonFinite(NonFiniteFloat {
            path: String::new(),
            value,
        }))
    }

    fn serialize_f32(self, value: f32) -> Visit {
        self.serialize_f64(f64::from(value))
    }

    accept! {
        serialize_bool(bool)
        serialize_i8(i8)
        serialize_i16(i16)
        serialize_i32(i32)
        serialize_i64(i64)
        serialize_i128(i128)
        serialize_u8(u8)
        serialize_u16(u16)
        serialize_u32(u32)
        serialize_u64(u64)
        serialize_u128(u128)
        serialize_char(char)
        serialize_str(&str)
        serialize_bytes(&[u8])
        serialize_none()
        serialize_unit()
        serialize_unit_struct(&'static str)
        serialize_unit_variant(&'static str, u32, &'static str)
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Visit {
        value.serialize(self)
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(self, _: &'static str, value: &T) -> Visit {
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        value: &T,
    ) -> Visit {
        value
            .serialize(self)
            .map_err(|stop| stop.under(format_args!(".{variant}")))
    }

    open! {
        serialize_seq(Option<usize>)
        serialize_tuple(usize)
        serialize_tuple_struct(&'static str, usize)
        serialize_map(Option<usize>)
        serialize_struct(&'static str, usize)
    }

    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        _: usize,
    ) -> Result<Inside, Stop> {
        Ok(Inside {
            variant: Some(variant),
            ..Inside::default()
        })
    }

    fn serialize_struct_variant(
        self,
        name: &'static str,
        index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Inside, Stop> {
        self.serialize_tuple_variant(name, index, variant, len)
    }
}

/// A sequence, map or struct whose parts are being visited.
#[derive(Default)]
struct Inside {
    /// The enum variant the parts belong to, which JSON writes as a level of its own.
    variant: Option<&'static str>,
    /// How many elements of a sequence have been visited.
    index: usize,
    /// The map key whose value comes next.
    key: String,
}

impl Inside {
    fn visit<T: Serialize + ?Sized>(&self, step: impl Display, value: &T) -> Visit {
        value.serialize(Check).map_err(|stop| {
            let stop = stop.under(step);
            match self.variant {
                Some(variant) => stop.under(format_args!(".{variant}")),
                None => stop,
            }
        })
    }
}

macro_rules! visit_elements {
    ($($kind:ident $method:ident)*) => {$(
        impl ser::$kind for Inside {
            type Ok = ();
            type Error = Stop;

            fn $method<T: Serialize + ?Sized>(&mut self, value: &T) -> Visit {
                self.visit(format_args!("[{}]", self.index), value)?;
                self.index += 1;
                Ok(())
            }

            fn end(self) -> Visit {
                Ok(())
            }
        }
    )*};
}

visit_elements! {
    SerializeSeq serialize_element
    SerializeTuple serialize_element
    SerializeTupleStruct serialize_field
    SerializeTupleVariant serialize_field
}

macro_rules! visit_fields {
    ($($kind:ident)*) => {$(
        impl ser::$kind for Inside {
            type Ok = ();
            type Error = Stop;

            fn serialize_field<T: Serialize + ?Sized>(
                &mut self,
                name: &'static str,
                value: &T,
            ) -> Visit {
                self.visit(format_args!(".{name}"), value)
            }

            fn end(self) -> Visit {
                Ok(())
            }
        }
    )*};
}

visit_fields! { SerializeStruct SerializeStructVariant }

impl ser::SerializeMap for Inside {
    type Ok = ();
    type Error = Stop;

    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Visit {
        self.key = match serde_json::to_value(key).map_err(ser::Error::custom)? {
            serde_json::Value::String(name) => name,
            other => other.to_string(),
        };
        Ok(())
    }

    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Visit {
        self.visit(format_args!(".{}", self.key), value)
    }

    fn end(self) -> Visit {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Serialize;
    use std::collections::BTreeMap;

    #[derive(Serialize)]
    struct Leaf {
        edf: f64,
        name: String,
    }

    #[derive(Serialize)]
    struct Root {
        blocks: Vec<Leaf>,
        scale: Option<f64>,
        counts: Vec<u32>,
        by_term: BTreeMap<String, f64>,
    }

    fn root() -> Root {
        Root {
            blocks: vec![
                Leaf {
                    edf: 1.0,
                    name: "a".to_string(),
                },
                Leaf {
                    edf: 2.0,
                    name: "b".to_string(),
                },
            ],
            scale: Some(0.5),
            counts: vec![1, 2, 3],
            by_term: BTreeMap::from([("s(x)".to_string(), 3.25)]),
        }
    }

    #[test]
    fn all_finite_payload_passes() {
        assert!(ensure_serialized_floats_are_finite(&root()).is_ok());
    }

    #[test]
    fn nested_sequence_element_reports_indexed_path() {
        let mut value = root();
        value.blocks[1].edf = f64::NAN;
        let err = ensure_serialized_floats_are_finite(&value).unwrap_err();
        assert_eq!(err.path, "blocks[1].edf");
        assert!(err.value.is_nan());
        assert!(
            err.to_string().contains("blocks[1].edf must be finite"),
            "message should name the path: {err}"
        );
    }

    #[test]
    fn optional_scalar_reports_its_field() {
        let mut value = root();
        value.scale = Some(f64::INFINITY);
        let err = ensure_serialized_floats_are_finite(&value).unwrap_err();
        assert_eq!(err.path, "scale");
        assert_eq!(err.value, f64::INFINITY);
    }

    #[test]
    fn map_value_reports_its_key() {
        let mut value = root();
        value
            .by_term
            .insert("s(z)".to_string(), f64::NEG_INFINITY);
        let err = ensure_serialized_floats_are_finite(&value).unwrap_err();
        assert_eq!(err.path, "by_term.s(z)");
    }

    #[test]
    fn none_is_not_a_non_finite_float() {
        let mut value = root();
        value.scale = None;
        assert!(ensure_serialized_floats_are_finite(&value).is_ok());
    }

    #[test]
    fn bare_scalar_has_empty_path() {
        let err = ensure_serialized_floats_are_finite(&f64::NAN).unwrap_err();
        assert!(err.path.is_empty());
        assert!(err.to_string().starts_with("value must be finite"));
    }

    #[test]
    fn f32_non_finite_is_caught_and_widened() {
        #[derive(Serialize)]
        struct Small {
            w: f32,
        }
        let err = ensure_serialized_floats_are_finite(&Small { w: f32::NAN }).unwrap_err();
        assert_eq!(err.path, "w");
        assert!(err.value.is_nan());
    }

    #[test]
    fn enum_variants_are_a_level_of_the_path() {
        #[derive(Serialize)]
        enum Node {
            Scale { phi: f64 },
            Raw(f64),
            Pair(f64, f64),
        }
        #[derive(Serialize)]
        struct Holder {
            node: Node,
        }
        let err =
            ensure_serialized_floats_are_finite(&Holder { node: Node::Scale { phi: f64::NAN } })
                .unwrap_err();
        assert_eq!(err.path, "node.Scale.phi");
        let err = ensure_serialized_floats_are_finite(&Holder {
            node: Node::Raw(f64::INFINITY),
        })
        .unwrap_err();
        assert_eq!(err.path, "node.Raw");
        let err = ensure_serialized_floats_are_finite(&Holder {
            node: Node::Pair(1.0, f64::NAN),
        })
        .unwrap_err();
        assert_eq!(err.path, "node.Pair[1]");
    }

    #[test]
    fn a_finite_branch_before_the_bad_one_is_not_in_the_path() {
        #[derive(Serialize)]
        struct Two {
            first: Vec<Leaf>,
            second: f64,
        }
        let err = ensure_serialized_floats_are_finite(&Two {
            first: vec![Leaf {
                edf: 1.0,
                name: "ok".to_string(),
            }],
            second: f64::NAN,
        })
        .unwrap_err();
        assert_eq!(err.path, "second");
    }

    #[test]
    fn enum_keyed_map_reports_the_variant_as_its_key() {
        // A unit-variant key is written as the bare variant name, so that is the
        // segment the path must carry.
        #[derive(Serialize, PartialEq, Eq, PartialOrd, Ord)]
        enum Term {
            Linear,
            Smooth,
        }
        #[derive(Serialize)]
        struct Holder {
            by_term: BTreeMap<Term, f64>,
        }
        let err = ensure_serialized_floats_are_finite(&Holder {
            by_term: BTreeMap::from([(Term::Linear, 1.0), (Term::Smooth, f64::NAN)]),
        })
        .unwrap_err();
        assert_eq!(err.path, "by_term.Smooth");
        let by_number = BTreeMap::from([(7_i128, vec![0.0, f64::NAN])]);
        let err = ensure_serialized_floats_are_finite(&by_number).unwrap_err();
        assert_eq!(err.path, "7[1]");
    }

    #[test]
    fn walk_agrees_with_what_serde_json_would_write() {
        // The contract: the guard rejects exactly the payloads whose JSON
        // rendering contains a `null` that came from a float. Verify on a value
        // that serde_json silently lossy-renders.
        let mut value = root();
        value.blocks[0].edf = f64::NAN;
        let json = serde_json::to_string(&value).expect("serde_json renders NaN as null");
        assert!(
            json.contains("\"edf\":null"),
            "precondition: serde_json writes NaN as null, got {json}"
        );
        assert!(ensure_serialized_floats_are_finite(&value).is_err());
    }
}
