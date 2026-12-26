//! `gam fit-events --save-model` and `gam forecast-events` are two processes with one
//! model between them: the second forecasts what the first did, bit for bit, whatever
//! the order of the event rows, and refuses what is no such model.

use gam::ErrorCategory;
use serde_json::Value;
use std::process::{Command, Output};

fn gam(args: &[&str]) -> Output {
    Command::new(gam_test_support::gam_binary!()).args(args).output().expect("spawn gam CLI")
}

#[test]
fn a_saved_event_history_model_forecasts_in_another_process_what_it_did_in_its_own() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let path = |name: &str| scratch.path().join(name).to_str().expect("UTF-8 path").to_string();
    // Sixty people under follow-up for four years, no covariates, and a second cause of
    // death that nobody had.
    let (mut subjects, mut events) = (String::from("id,entry,exit\n"), Vec::new());
    for i in 0..60 {
        let dies = i % 5 == 0;
        subjects += &format!("p{i},0,{}\n", if dies { 2.5 } else { 4.0 });
        if dies {
            events.push(format!("p{i},2.5,cvd_death"));
        }
        if i % 3 == 0 {
            events.push(format!("p{i},{},diagnosis", 0.5 + 0.03 * f64::from(i)));
        }
        events.push(format!("p{i},{},visit", 0.25 + 0.02 * f64::from(i)));
    }
    std::fs::write(path("subjects.csv"), subjects).expect("write subjects");
    std::fs::write(path("events.csv"), format!("id,time,mark\n{}\n", events.join("\n"))).expect("write events");
    events.reverse();
    std::fs::write(path("reversed.csv"), format!("id,time,mark\n{}\n", events.join("\n"))).expect("write events");

    let (subjects, model) = (path("subjects.csv"), path("model.json"));
    let window = ["--subjects", &subjects, "--forecast-cutoff", "2", "--horizons-after-exit", "0.5,3"];
    let marks = "diagnosis:once,cvd_death:terminal,other_death:terminal,visit:recurrent";
    let forecasts = |command: &[&str], out: &str| -> Value {
        let run = gam(&[command, &window, &["--out", &path(out)]].concat());
        assert_eq!(run.status.code(), Some(0), "{}", String::from_utf8_lossy(&run.stderr));
        let text = std::fs::read_to_string(path(out)).expect("read the document");
        serde_json::from_str::<Value>(&text).expect("parse the document")["forecasts"].take()
    };
    let fit = ["fit-events", "--events", &path("events.csv"), "--marks", marks, "--formula", "1", "--save-model", &model];
    let fitted = forecasts(&fit, "fit.json");
    let first = &fitted[0];
    assert_eq!((fitted.as_array().map(Vec::len), &first["id"]), (Some(60), &Value::from("p0")));
    // Column 2 is the cause nobody died of: a small finite risk with a spread, not zero.
    let unseen = [&first["expected_counts"][1][2], &first["expected_count_sd"][1][2]].map(|v| v.as_f64().expect("a number"));
    assert!(unseen.iter().all(|&v| v > 0.0 && v < 0.05), "{unseen:?}");
    for table in ["events.csv", "reversed.csv"] {
        let reloaded = forecasts(&["forecast-events", "--events", &path(table), "--model", &model], "again.json");
        assert_eq!(reloaded, fitted, "{table}");
    }

    std::fs::write(path("other.json"), "{\"kind\": \"gam\", \"version\": 1, \"model\": {}}").expect("write another kind");
    let refused = gam(&[&["forecast-events", "--events", &path("events.csv"), "--model", &path("other.json")][..], &window].concat());
    assert_eq!(refused.status.code(), Some(i32::from(ErrorCategory::Data.exit_code())));
}

/// What is known of people before they enter reaches the fit and the forecasts from the tables:
/// earlier events, and since when the record is complete.
#[test]
fn what_is_known_at_entry_moves_a_forecast_from_the_tables_4635() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let path = |name: &str| scratch.path().join(name).to_str().expect("UTF-8 path").to_string();
    // Everybody enters at 2 and is followed to 4. Every other person is ill once in a while,
    // before entry and after, and the rest hardly ever. A third have no known record start.
    // One in four of the ill had a diagnosis before entry.
    let mut events = String::from("id,time,mark\n");
    let (mut known, mut blank, mut plain) = (String::from("id,entry,exit,history_start\n"), String::new(), String::from("id,entry,exit\n"));
    blank += &known;
    for i in 0..60 {
        let ill: &[f64] = if i % 2 == 0 { &[0.3, 1.4, 2.5, 3.6] } else if i % 10 == 1 { &[2.6] } else { &[] };
        for time in ill {
            events += &format!("p{i},{},illness\n", time + 0.003 * f64::from(i));
        }
        if i % 8 == 4 {
            events += &format!("p{i},1.7,diagnosis\n");
        } else if i % 8 == 2 {
            events += &format!("p{i},2.9,diagnosis\n");
        }
        known += &format!("p{i},2,4,{}\n", if i % 3 == 2 { "" } else { "0" });
        blank += &format!("p{i},2,4,\n");
        plain += &format!("p{i},2,4\n");
    }
    for (name, table) in [("events.csv", &events), ("known.csv", &known), ("blank.csv", &blank), ("plain.csv", &plain)] {
        std::fs::write(path(name), table).expect("write a table");
    }
    let (events, model) = (path("events.csv"), path("model.json"));
    let forecasts = |command: &[&str], subjects: &str, out: &str| -> Value {
        let tables = ["--subjects", &path(subjects), "--events", &events, "--horizons-after-exit", "1", "--out", &path(out)];
        let run = gam(&[command, &tables].concat());
        assert_eq!(run.status.code(), Some(0), "{}", String::from_utf8_lossy(&run.stderr));
        let text = std::fs::read_to_string(path(out)).expect("read the document");
        serde_json::from_str::<Value>(&text).expect("parse the document")["forecasts"].take()
    };
    let fitted = forecasts(&["fit-events", "--marks", "illness:recurrent,diagnosis:once", "--formula", "1", "--save-model", &model], "known.csv", "fit.json");
    let forecast = ["forecast-events", "--model", &model];
    assert_eq!(forecasts(&forecast, "known.csv", "known.json"), fitted);
    // Forecast from the entry itself, where nothing but the time before it tells people apart.
    let at_entry = [&forecast[..], &["--forecast-cutoff", "2.0001"]].concat();
    let [known, blank, plain] = ["known", "blank", "plain"].map(|name| forecasts(&at_entry, &format!("{name}.csv"), &format!("{name}.json")));
    assert_eq!(blank, plain, "an empty cell and no column both say that it is not known");
    let expected = |forecasts: &Value, person: usize| forecasts[person]["expected_counts"][0][0].as_f64().expect("a number");
    // p0 was ill twice before entry, p3 never, and p4 was ill twice and has the diagnosis.
    assert!(expected(&known, 0) > expected(&plain, 0), "being ill twice in two years says something");
    assert!(expected(&known, 3) < expected(&plain, 3), "a record without events says something");
    assert_eq!(expected(&plain, 0), expected(&plain, 3), "being ill twice in an unknown time does not");
    assert!(expected(&plain, 4) > expected(&plain, 3), "a diagnosis does");

    std::fs::write(path("late.csv"), "id,entry,exit,history_start\np0,2,4,3\n").expect("write a table");
    let refused = gam(&[&forecast[..], &["--subjects", &path("late.csv"), "--events", &events, "--horizons-after-exit", "1"]].concat());
    assert_eq!(refused.status.code(), Some(i32::from(ErrorCategory::Data.exit_code())));
}
