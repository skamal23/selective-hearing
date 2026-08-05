use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager, RunEvent, State};

#[derive(Default)]
struct ProcessState {
    child: Mutex<Option<Child>>,
}

#[derive(Default)]
struct TranscriptProcessState {
    gate: Mutex<()>,
    active: Mutex<HashSet<PathBuf>>,
    children: Mutex<HashMap<PathBuf, Child>>,
}

#[derive(Default)]
struct PersonMaskState {
    process: Mutex<Option<PersonMaskProcess>>,
    sequence: AtomicU64,
}

struct PersonMaskProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

#[derive(Serialize)]
struct PersonMaskHelperRequest<'a> {
    request_id: u64,
    input_path: &'a str,
    output_path: &'a str,
    face_x: f64,
    face_y: f64,
}

#[derive(Deserialize)]
struct PersonMaskHelperResponse {
    request_id: u64,
    status: String,
    output_path: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PersonMaskResponse {
    request_id: u64,
    png_base64: String,
}

const MAX_PERSON_MASK_FRAME_BYTES: usize = 16 * 1024 * 1024;
const MAX_PERSON_MASK_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
const MAX_PERSON_MASK_LINE_BYTES: usize = 64 * 1024;

fn project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|path| path.parent())
        .expect("desktop project must be nested inside the Python project")
        .to_path_buf()
}

fn person_mask_helper_candidates(executable: &std::path::Path, root: PathBuf) -> Vec<PathBuf> {
    let bundled = executable
        .parent()
        .and_then(|macos| macos.parent())
        .map(|contents| {
            contents
                .join("Resources/bin")
                .join("selective-hearing-person-mask")
        });
    let development = root.join("native/person-mask/.build/release/selective-hearing-person-mask");

    bundled.into_iter().chain([development]).collect()
}

fn person_mask_helper_path() -> Result<PathBuf, String> {
    let executable = std::env::current_exe()
        .map_err(|error| format!("Could not locate the Selective Hearing executable: {error}"))?;
    let candidates = person_mask_helper_candidates(&executable, project_root());
    candidates
        .iter()
        .find(|path| path.is_file())
        .cloned()
        .ok_or_else(|| {
            let searched = candidates
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "Person-mask helper is missing. Run scripts/bootstrap.sh first. Searched: {searched}"
            )
        })
}

fn transcriber_helper_candidates(executable: &std::path::Path, root: PathBuf) -> Vec<PathBuf> {
    let bundled = executable
        .parent()
        .and_then(|macos| macos.parent())
        .map(|contents| {
            contents
                .join("Resources/bin")
                .join("selective-hearing-transcriber")
        });
    let development = root.join("native/diarizer/.build/release/selective-hearing-transcriber");
    bundled.into_iter().chain([development]).collect()
}

fn transcriber_helper_path() -> Result<PathBuf, String> {
    let executable = std::env::current_exe()
        .map_err(|error| format!("Could not locate the Selective Hearing executable: {error}"))?;
    let candidates = transcriber_helper_candidates(&executable, project_root());
    candidates
        .iter()
        .find(|path| path.is_file())
        .cloned()
        .ok_or_else(|| {
            let searched = candidates
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "Local transcription helper is missing. Run scripts/bootstrap.sh first. Searched: {searched}"
            )
        })
}

fn reserve_transcript_job(active: &mut HashSet<PathBuf>, manifest: PathBuf) -> bool {
    active.insert(manifest)
}

fn stop_process_tree(child: &mut Child) {
    let group = format!("-{}", child.id());
    let _ = Command::new("/bin/kill").args(["-TERM", &group]).status();
    for _ in 0..20 {
        if child.try_wait().ok().flatten().is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(25));
    }
    let _ = Command::new("/bin/kill").args(["-KILL", &group]).status();
    if child.try_wait().ok().flatten().is_none() {
        let _ = child.wait();
    }
}

fn spawn_person_mask_process() -> Result<PersonMaskProcess, String> {
    let path = person_mask_helper_path()?;
    let mut child = Command::new(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|error| error.to_string())?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| "Could not open person-mask helper input".to_string())?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Could not open person-mask helper output".to_string())?;
    Ok(PersonMaskProcess {
        child,
        stdin,
        stdout: BufReader::new(stdout),
    })
}

fn decode_person_mask_frame(frame_base64: &str) -> Result<Vec<u8>, String> {
    if frame_base64.len() > MAX_PERSON_MASK_FRAME_BYTES * 3 / 2 {
        return Err("Person-mask frame is too large".into());
    }
    let bytes = BASE64
        .decode(frame_base64)
        .map_err(|_| "Person-mask frame is not valid base64".to_string())?;
    if bytes.len() > MAX_PERSON_MASK_FRAME_BYTES {
        return Err("Person-mask frame is too large".into());
    }
    let png = bytes.starts_with(b"\x89PNG\r\n\x1a\n");
    let jpeg = bytes.starts_with(b"\xff\xd8\xff");
    if !png && !jpeg {
        return Err("Person-mask frame must be PNG or JPEG".into());
    }
    Ok(bytes)
}

fn parse_person_mask_response(
    line: &str,
    expected_request_id: u64,
    expected_output: &std::path::Path,
) -> Result<PersonMaskResponse, String> {
    if line.len() > MAX_PERSON_MASK_LINE_BYTES {
        return Err("Person-mask helper response is too large".into());
    }
    let response: PersonMaskHelperResponse =
        serde_json::from_str(line).map_err(|_| "Malformed person-mask response".to_string())?;
    if response.request_id != expected_request_id {
        return Err("Person-mask helper returned a mismatched request".into());
    }
    if response.status != "ok" {
        return Err("Person not found in the selected frame".into());
    }
    if response.output_path.as_deref() != expected_output.to_str() {
        return Err("Person-mask helper returned an unexpected output path".into());
    }
    let png = std::fs::read(expected_output).map_err(|error| error.to_string())?;
    if png.len() > MAX_PERSON_MASK_RESPONSE_BYTES || !png.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err("Person-mask helper returned an invalid PNG".into());
    }
    Ok(PersonMaskResponse {
        request_id: expected_request_id,
        png_base64: BASE64.encode(png),
    })
}

fn exchange_person_mask(
    process: &mut PersonMaskProcess,
    request_id: u64,
    input: &std::path::Path,
    output: &std::path::Path,
    face_x: f64,
    face_y: f64,
) -> Result<Option<PersonMaskResponse>, String> {
    let request = PersonMaskHelperRequest {
        request_id,
        input_path: input
            .to_str()
            .ok_or_else(|| "Person-mask input path is not UTF-8".to_string())?,
        output_path: output
            .to_str()
            .ok_or_else(|| "Person-mask output path is not UTF-8".to_string())?,
        face_x,
        face_y,
    };
    let mut line = serde_json::to_vec(&request).map_err(|error| error.to_string())?;
    line.push(b'\n');
    process
        .stdin
        .write_all(&line)
        .and_then(|_| process.stdin.flush())
        .map_err(|error| error.to_string())?;

    let mut response_line = String::new();
    let bytes = process
        .stdout
        .read_line(&mut response_line)
        .map_err(|error| error.to_string())?;
    if bytes == 0 {
        return Err("Person-mask helper exited unexpectedly".into());
    }
    let response: PersonMaskHelperResponse = serde_json::from_str(response_line.trim_end())
        .map_err(|_| "Malformed person-mask response".to_string())?;
    if response.request_id != request_id {
        return Err("Person-mask helper returned a mismatched request".into());
    }
    if response.status != "ok" {
        return Ok(None);
    }
    parse_person_mask_response(response_line.trim_end(), request_id, output).map(Some)
}

fn stop_person_mask_process(process: &mut Option<PersonMaskProcess>) {
    if let Some(mut process) = process.take() {
        let _ = process.child.kill();
        let _ = process.child.wait();
    }
}

fn bridge_command(arguments: &[String]) -> Result<Command, String> {
    let root = project_root();
    let python = root.join(".venv/bin/python");
    if !python.is_file() {
        return Err(format!(
            "Python environment is missing at {}. Run scripts/bootstrap.sh first.",
            python.display()
        ));
    }
    let mut command = Command::new(python);
    command
        .current_dir(root)
        .process_group(0)
        .arg("-m")
        .arg("selective_hearing.bridge")
        .args(arguments)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    Ok(command)
}

fn parse_bridge_output(output: std::process::Output) -> Result<Value, String> {
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
    let mut response = None;
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if let Ok(value) = serde_json::from_str::<Value>(line) {
            response = Some(value);
        }
    }
    let response = response.ok_or_else(|| {
        if stderr.is_empty() {
            "The processing engine returned no response".to_string()
        } else {
            stderr.clone()
        }
    })?;
    if response.get("type").and_then(Value::as_str) == Some("error") {
        return Err(response["message"]
            .as_str()
            .unwrap_or("The processing engine failed")
            .to_string());
    }
    if !output.status.success() {
        return Err(if stderr.is_empty() {
            "The processing engine exited unexpectedly".to_string()
        } else {
            stderr
        });
    }
    Ok(response)
}

async fn run_bridge(arguments: Vec<String>) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let output = bridge_command(&arguments)?
            .output()
            .map_err(|error| error.to_string())?;
        parse_bridge_output(output)
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn probe_video(path: String) -> Result<Value, String> {
    let response = run_bridge(vec!["probe".into(), path]).await?;
    Ok(response["video"].clone())
}

#[tauri::command]
async fn list_recent_projects() -> Result<Value, String> {
    let response = run_bridge(vec!["recent".into()]).await?;
    Ok(response["projects"].clone())
}

#[tauri::command]
async fn load_prepared_project(manifest_path: String) -> Result<Value, String> {
    let response = run_bridge(vec!["project".into(), manifest_path]).await?;
    Ok(response["project"].clone())
}

#[tauri::command]
async fn get_transcript(manifest_path: String) -> Result<Value, String> {
    let response = run_bridge(vec!["transcript-status".into(), manifest_path]).await?;
    Ok(response["transcript"].clone())
}

#[tauri::command]
fn start_processing(
    app: AppHandle,
    state: State<'_, Arc<ProcessState>>,
    video_path: String,
) -> Result<(), String> {
    let mut command = bridge_command(&["prepare".into(), video_path])?;
    let mut child = command.spawn().map_err(|error| error.to_string())?;
    let stdout = match child.stdout.take() {
        Some(stdout) => stdout,
        None => {
            stop_process_tree(&mut child);
            return Err("Could not read processing progress".to_string());
        }
    };
    let stderr = child.stderr.take();
    {
        let mut current = match state.child.lock() {
            Ok(current) => current,
            Err(_) => {
                stop_process_tree(&mut child);
                return Err("Processing state is unavailable".to_string());
            }
        };
        if current.is_some() {
            stop_process_tree(&mut child);
            return Err("A video is already being prepared".into());
        }
        *current = Some(child);
    }

    let state = Arc::clone(state.inner());
    tauri::async_runtime::spawn(async move {
        let worker_app = app.clone();
        let result = tauri::async_runtime::spawn_blocking(move || {
            let stderr_handle = stderr.map(|stream| {
                std::thread::spawn(move || {
                    let mut output = String::new();
                    let mut reader = BufReader::new(stream);
                    let _ = reader.read_to_string(&mut output);
                    output
                })
            });
            let reader = BufReader::new(stdout);
            let mut completed = false;
            let mut failure = None;
            for line in reader.lines().map_while(Result::ok) {
                let Ok(payload) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                match payload.get("type").and_then(Value::as_str) {
                    Some("progress") => {
                        let _ = worker_app.emit("processing-progress", payload);
                    }
                    Some("complete") => {
                        completed = true;
                        let _ = worker_app.emit("processing-complete", payload["project"].clone());
                    }
                    Some("error") => {
                        failure = payload["message"].as_str().map(str::to_owned);
                    }
                    _ => {}
                }
            }
            let status = state
                .child
                .lock()
                .ok()
                .and_then(|mut current| current.take())
                .and_then(|mut child| child.wait().ok());
            let stderr = stderr_handle
                .and_then(|handle| handle.join().ok())
                .unwrap_or_default();
            if !completed {
                let message = failure.unwrap_or_else(|| {
                    if stderr.trim().is_empty() {
                        match status.and_then(|value| value.code()) {
                            Some(code) => format!("Processing stopped with exit code {code}"),
                            None => "Processing was cancelled".to_string(),
                        }
                    } else {
                        stderr
                            .trim()
                            .lines()
                            .last()
                            .unwrap_or("Processing failed")
                            .to_string()
                    }
                });
                let _ = worker_app.emit("processing-error", message);
            }
        })
        .await;
        if let Err(error) = result {
            let _ = app.emit("processing-error", error.to_string());
        }
    });
    Ok(())
}

#[tauri::command]
fn cancel_processing(state: State<'_, Arc<ProcessState>>) -> Result<(), String> {
    let mut current = state
        .child
        .lock()
        .map_err(|_| "Processing state is unavailable")?;
    if let Some(child) = current.as_mut() {
        stop_process_tree(child);
    }
    Ok(())
}

#[tauri::command]
fn start_transcription(
    app: AppHandle,
    state: State<'_, Arc<TranscriptProcessState>>,
    manifest_path: String,
) -> Result<(), String> {
    let manifest = PathBuf::from(&manifest_path)
        .canonicalize()
        .map_err(|error| format!("Transcript project is unavailable: {error}"))?;
    let _gate = state
        .gate
        .lock()
        .map_err(|_| "Transcript state is unavailable")?;
    {
        let active = state
            .active
            .lock()
            .map_err(|_| "Transcript state is unavailable")?;
        if active.contains(&manifest) {
            return Ok(());
        }
    }
    let mut previous = {
        let mut children = state
            .children
            .lock()
            .map_err(|_| "Transcript state is unavailable")?;
        children.drain().map(|(_, child)| child).collect::<Vec<_>>()
    };
    for child in &mut previous {
        stop_process_tree(child);
    }
    {
        let mut active = state
            .active
            .lock()
            .map_err(|_| "Transcript state is unavailable")?;
        active.clear();
        reserve_transcript_job(&mut active, manifest.clone());
    }

    let helper = match transcriber_helper_path() {
        Ok(path) => path,
        Err(error) => {
            if let Ok(mut active) = state.active.lock() {
                active.remove(&manifest);
            }
            return Err(error);
        }
    };
    let mut command = match bridge_command(&[
        "transcribe".into(),
        manifest.display().to_string(),
        helper.display().to_string(),
    ]) {
        Ok(command) => command,
        Err(error) => {
            if let Ok(mut active) = state.active.lock() {
                active.remove(&manifest);
            }
            return Err(error);
        }
    };
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            if let Ok(mut active) = state.active.lock() {
                active.remove(&manifest);
            }
            return Err(error.to_string());
        }
    };
    let stdout = match child.stdout.take() {
        Some(stdout) => stdout,
        None => {
            stop_process_tree(&mut child);
            if let Ok(mut active) = state.active.lock() {
                active.remove(&manifest);
            }
            return Err("Could not read transcription progress".to_string());
        }
    };
    let stderr = child.stderr.take();
    {
        let mut children = match state.children.lock() {
            Ok(children) => children,
            Err(_) => {
                stop_process_tree(&mut child);
                if let Ok(mut active) = state.active.lock() {
                    active.remove(&manifest);
                }
                return Err("Transcript state is unavailable".to_string());
            }
        };
        children.insert(manifest.clone(), child);
    }

    let state = Arc::clone(state.inner());
    tauri::async_runtime::spawn(async move {
        let worker_app = app.clone();
        let event_manifest = manifest.display().to_string();
        let result = tauri::async_runtime::spawn_blocking(move || {
            let stderr_handle = stderr.map(|stream| {
                std::thread::spawn(move || {
                    let mut output = String::new();
                    let mut reader = BufReader::new(stream);
                    let _ = reader.read_to_string(&mut output);
                    output
                })
            });
            let reader = BufReader::new(stdout);
            let mut completed = false;
            let mut failure = None;
            for line in reader.lines().map_while(Result::ok) {
                let Ok(payload) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                match payload.get("type").and_then(Value::as_str) {
                    Some("progress") => {
                        let _ = worker_app.emit("transcript-progress", payload);
                    }
                    Some("complete") => {
                        completed = true;
                        let _ = worker_app.emit("transcript-ready", payload);
                    }
                    Some("error") => {
                        failure = payload["message"].as_str().map(str::to_owned);
                    }
                    _ => {}
                }
            }
            let status = state
                .children
                .lock()
                .ok()
                .and_then(|mut children| children.remove(&manifest))
                .and_then(|mut child| child.wait().ok());
            if let Ok(mut active) = state.active.lock() {
                active.remove(&manifest);
            }
            let stderr = stderr_handle
                .and_then(|handle| handle.join().ok())
                .unwrap_or_default();
            if !completed {
                let message = failure.unwrap_or_else(|| {
                    if stderr.trim().is_empty() {
                        match status.and_then(|value| value.code()) {
                            Some(code) => format!("Transcription stopped with exit code {code}"),
                            None => "Transcription stopped".to_string(),
                        }
                    } else {
                        stderr
                            .trim()
                            .lines()
                            .last()
                            .unwrap_or("Transcription failed")
                            .to_string()
                    }
                });
                let _ = worker_app.emit(
                    "transcript-error",
                    json!({"manifestPath": event_manifest, "message": message}),
                );
            }
        })
        .await;
        if let Err(error) = result {
            let _ = app.emit(
                "transcript-error",
                json!({"manifestPath": manifest_path, "message": error.to_string()}),
            );
        }
    });
    Ok(())
}

#[tauri::command]
async fn export_audio(
    manifest_path: String,
    track_id: String,
    destination: String,
) -> Result<String, String> {
    let response = run_bridge(vec![
        "export-audio".into(),
        manifest_path,
        track_id,
        destination,
    ])
    .await?;
    Ok(response["path"].as_str().unwrap_or_default().to_string())
}

#[tauri::command]
async fn export_video(
    manifest_path: String,
    track_id: String,
    destination: String,
) -> Result<String, String> {
    let response = run_bridge(vec![
        "export-video".into(),
        manifest_path,
        track_id,
        destination,
    ])
    .await?;
    Ok(response["path"].as_str().unwrap_or_default().to_string())
}

#[tauri::command]
async fn export_transcript(
    manifest_path: String,
    format: String,
    destination: String,
    speaker_id: Option<String>,
) -> Result<String, String> {
    let mut arguments = vec![
        "export-transcript".into(),
        manifest_path,
        format,
        destination,
    ];
    if let Some(speaker_id) = speaker_id {
        arguments.extend(["--speaker-id".into(), speaker_id]);
    }
    let response = run_bridge(arguments).await?;
    Ok(response["path"].as_str().unwrap_or_default().to_string())
}

#[tauri::command]
async fn segment_person(
    state: State<'_, Arc<PersonMaskState>>,
    request_id: u64,
    frame_base64: String,
    face_x: f64,
    face_y: f64,
) -> Result<Option<PersonMaskResponse>, String> {
    if !face_x.is_finite()
        || !face_y.is_finite()
        || !(0.0..=1.0).contains(&face_x)
        || !(0.0..=1.0).contains(&face_y)
    {
        return Err("Person-mask face point is invalid".into());
    }

    let state = Arc::clone(state.inner());
    tauri::async_runtime::spawn_blocking(move || {
        let frame = decode_person_mask_frame(&frame_base64)?;
        let sequence = state.sequence.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join("selective-hearing-person-mask");
        std::fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
        let extension = if frame.starts_with(b"\x89PNG") {
            "png"
        } else {
            "jpg"
        };
        let input = directory.join(format!(
            "frame-{}-{sequence}.{extension}",
            std::process::id()
        ));
        let output = directory.join(format!("mask-{}-{sequence}.png", std::process::id()));
        std::fs::write(&input, frame).map_err(|error| error.to_string())?;

        let result = (|| {
            let mut current = state
                .process
                .lock()
                .map_err(|_| "Person-mask state is unavailable".to_string())?;
            if current.is_none() {
                *current = Some(spawn_person_mask_process()?);
            }
            let first = exchange_person_mask(
                current
                    .as_mut()
                    .expect("person-mask process was initialized"),
                request_id,
                &input,
                &output,
                face_x,
                face_y,
            );
            if first.is_ok() {
                return first;
            }

            stop_person_mask_process(&mut current);
            *current = Some(spawn_person_mask_process()?);
            exchange_person_mask(
                current.as_mut().expect("person-mask process was restarted"),
                request_id,
                &input,
                &output,
                face_x,
                face_y,
            )
        })();

        let _ = std::fs::remove_file(input);
        let _ = std::fs::remove_file(output);
        result
    })
    .await
    .map_err(|error| error.to_string())?
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .manage(Arc::new(ProcessState::default()))
        .manage(Arc::new(TranscriptProcessState::default()))
        .manage(Arc::new(PersonMaskState::default()))
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            if cfg!(debug_assertions) {
                app.handle().plugin(
                    tauri_plugin_log::Builder::default()
                        .level(log::LevelFilter::Info)
                        .build(),
                )?;
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            probe_video,
            list_recent_projects,
            load_prepared_project,
            get_transcript,
            start_processing,
            cancel_processing,
            start_transcription,
            export_audio,
            export_video,
            export_transcript,
            segment_person,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Tauri application");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::ExitRequested { .. }) {
            let state = app_handle.state::<Arc<ProcessState>>();
            if let Ok(mut current) = state.child.lock() {
                if let Some(child) = current.as_mut() {
                    stop_process_tree(child);
                }
            };
            let person_mask_state = app_handle.state::<Arc<PersonMaskState>>();
            if let Ok(mut process) = person_mask_state.process.lock() {
                stop_person_mask_process(&mut process);
            };
            let transcript_state = app_handle.state::<Arc<TranscriptProcessState>>();
            if let Ok(mut children) = transcript_state.children.lock() {
                for child in children.values_mut() {
                    stop_process_tree(child);
                }
                children.clear();
            };
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_bridge_reads_real_recent_projects() {
        let output = bridge_command(&["recent".into()])
            .expect("the project Python environment should exist")
            .output()
            .expect("the Python bridge should launch");
        let response = parse_bridge_output(output).expect("the bridge should return valid JSON");

        assert_eq!(response["type"], "complete");
        assert!(response["projects"].is_array());
    }

    #[test]
    fn person_mask_response_requires_matching_id_and_png() {
        let root = std::env::temp_dir().join(format!(
            "selective-hearing-person-mask-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let output = root.join("mask.png");
        std::fs::write(&output, b"\x89PNG\r\n\x1a\nfixture").unwrap();
        let response = format!(
            "{{\"request_id\":7,\"status\":\"ok\",\"output_path\":{}}}",
            serde_json::to_string(&output).unwrap()
        );

        let parsed = parse_person_mask_response(&response, 7, &output).unwrap();
        assert_eq!(parsed.request_id, 7);
        assert!(parsed.png_base64.starts_with("iVBOR"));
        assert!(parse_person_mask_response(&response, 8, &output).is_err());

        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn person_mask_frame_validation_rejects_non_images_and_oversized_payloads() {
        assert!(decode_person_mask_frame("bm90IGFuIGltYWdl").is_err());
        let jpeg = base64::engine::general_purpose::STANDARD.encode(b"\xff\xd8\xfffixture");
        assert_eq!(
            decode_person_mask_frame(&jpeg).unwrap(),
            b"\xff\xd8\xfffixture"
        );
        assert!(decode_person_mask_frame(&"A".repeat(24 * 1024 * 1024)).is_err());
    }

    #[test]
    fn person_mask_helper_prefers_the_bundled_app_resource() {
        let executable =
            PathBuf::from("/Applications/Selective Hearing.app/Contents/MacOS/selective-hearing");
        let candidates = person_mask_helper_candidates(&executable, PathBuf::from("/workspace"));

        assert_eq!(
            candidates[0],
            PathBuf::from(
                "/Applications/Selective Hearing.app/Contents/Resources/bin/selective-hearing-person-mask"
            )
        );
        assert_eq!(
            candidates[1],
            PathBuf::from(
                "/workspace/native/person-mask/.build/release/selective-hearing-person-mask"
            )
        );
    }

    #[test]
    fn transcriber_helper_prefers_the_bundled_app_resource() {
        let executable =
            PathBuf::from("/Applications/Selective Hearing.app/Contents/MacOS/selective-hearing");
        let candidates = transcriber_helper_candidates(&executable, PathBuf::from("/workspace"));

        assert_eq!(
            candidates[0],
            PathBuf::from(
                "/Applications/Selective Hearing.app/Contents/Resources/bin/".to_owned()
                    + "selective-hearing-transcriber"
            )
        );
        assert_eq!(
            candidates[1],
            PathBuf::from(
                "/workspace/native/diarizer/.build/release/selective-hearing-transcriber"
            )
        );
    }

    #[test]
    fn transcript_job_reservation_is_idempotent() {
        let mut active = std::collections::HashSet::new();
        let manifest = PathBuf::from("/tmp/project/manifest.json");

        assert!(reserve_transcript_job(&mut active, manifest.clone()));
        assert!(!reserve_transcript_job(&mut active, manifest.clone()));
        active.remove(&manifest);
        assert!(reserve_transcript_job(&mut active, manifest));
    }
}
