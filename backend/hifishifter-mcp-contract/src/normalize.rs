//! Placement-time loudness normalization helpers shared by `hfs_edit` and
//! `hfs_plan_syllables`.
//!
//! The measurement is intentionally limited to the exact source window that is
//! placed, so splitting a syllable into head/vowel/tail does not change the
//! measured source and all parts can share one normalization gain.

use crate::contract::{
    NormalizeMode, NormalizeSpec, NORMALIZE_DEFAULT_PEAK_DBFS, NORMALIZE_DEFAULT_RMS_DBFS,
    NORMALIZE_MAX_GAIN,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct NormalizationOutcome {
    /// Linear gain to apply at placement time.
    pub gain: f32,
    /// JSON-safe receipt with measured values and the resolved target.
    pub details: Value,
}

fn dbfs(linear: f64) -> Option<f64> {
    (linear > 0.0 && linear.is_finite()).then(|| 20.0 * linear.log10())
}

fn measure_wav_window(
    path: &Path,
    start_sec: f64,
    end_sec: f64,
) -> Result<(f64, f64, u64, u32, u16), String> {
    use hound::{SampleFormat, WavReader};

    let mut reader = WavReader::open(path).map_err(|error| format!("cannot open WAV: {error}"))?;
    let spec = reader.spec();
    if spec.channels == 0 || spec.sample_rate == 0 {
        return Err("WAV has no channels/sample rate".into());
    }
    let sample_rate = spec.sample_rate;
    let channels = spec.channels;
    let total_frames = reader.duration() as u64;
    if total_frames == 0 {
        return Err("WAV has no audio frames".into());
    }
    let start_frame = ((start_sec.max(0.0) * f64::from(sample_rate)).floor() as u64)
        .min(total_frames.saturating_sub(1));
    let end_frame = ((end_sec.max(0.0) * f64::from(sample_rate)).ceil() as u64)
        .clamp(start_frame.saturating_add(1), total_frames);
    let first_sample = start_frame.saturating_mul(u64::from(channels));
    let last_sample = end_frame.saturating_mul(u64::from(channels));
    let sample_index = std::cell::Cell::new(0u64);
    let peak = std::cell::Cell::new(0.0f64);
    let sum_sq = std::cell::Cell::new(0.0f64);
    let measured = std::cell::Cell::new(0u64);

    let visit = |value: f32| -> bool {
        let index = sample_index.get();
        sample_index.set(index + 1);
        if index >= last_sample {
            return false;
        }
        if index < first_sample {
            return true;
        }
        let value = if value.is_finite() {
            f64::from(value)
        } else {
            0.0
        };
        let abs = value.abs();
        if abs > peak.get() {
            peak.set(abs);
        }
        sum_sq.set(sum_sq.get() + value * value);
        measured.set(measured.get() + 1);
        true
    };

    match (spec.sample_format, spec.bits_per_sample) {
        (SampleFormat::Int, 16) => {
            let scale = 1.0 / f64::from(i16::MAX);
            for sample in reader.samples::<i16>() {
                let value = sample.map_err(|error| format!("cannot read WAV samples: {error}"))?;
                if !visit((f64::from(value) * scale) as f32) {
                    break;
                }
            }
        }
        (SampleFormat::Int, 24) => {
            let scale = 1.0 / f64::from(1u32 << 23);
            for sample in reader.samples::<i32>() {
                let value = sample.map_err(|error| format!("cannot read WAV samples: {error}"))?;
                if !visit((f64::from(value) * scale) as f32) {
                    break;
                }
            }
        }
        (SampleFormat::Int, 32) => {
            let scale = 1.0 / f64::from(i32::MAX);
            for sample in reader.samples::<i32>() {
                let value = sample.map_err(|error| format!("cannot read WAV samples: {error}"))?;
                if !visit((f64::from(value) * scale) as f32) {
                    break;
                }
            }
        }
        (SampleFormat::Float, 32) => {
            for sample in reader.samples::<f32>() {
                let value = sample.map_err(|error| format!("cannot read WAV samples: {error}"))?;
                if !visit(value) {
                    break;
                }
            }
        }
        _ => {
            return Err(format!(
                "unsupported WAV sample format (float={:?}, bits={})",
                spec.sample_format, spec.bits_per_sample
            ))
        }
    }
    let measured = measured.get();
    if measured == 0 {
        return Err("normalization source window contains no samples".into());
    }
    let rms = (sum_sq.get() / measured as f64).sqrt();
    Ok((peak.get(), rms, measured, sample_rate, channels))
}

/// Measure one source window and compute its normalization gain.
///
/// `field` is included in the receipt/error so callers can report a precise
/// path such as `candidate[1].normalize`.
pub fn normalize_window(
    path: &Path,
    start_sec: f64,
    end_sec: f64,
    spec: &NormalizeSpec,
    field: &str,
) -> Result<NormalizationOutcome, String> {
    normalize_windows(&[(path, start_sec, end_sec)], spec, field)
}

/// Measure the union of one or more source windows and compute a single gain.
///
/// This is used by planned units: every part of one syllable (for example the
/// consonant and vowel of a CV placement) shares the gain measured over the
/// whole unit, instead of normalizing each slice independently. Overlapping or
/// adjacent windows in the same file are merged first so RMS is not double
/// counted.
pub fn normalize_windows(
    windows: &[(&Path, f64, f64)],
    spec: &NormalizeSpec,
    field: &str,
) -> Result<NormalizationOutcome, String> {
    let mode = spec.mode.unwrap_or(NormalizeMode::Peak);
    let default_target = match mode {
        NormalizeMode::Peak => NORMALIZE_DEFAULT_PEAK_DBFS,
        NormalizeMode::Rms => NORMALIZE_DEFAULT_RMS_DBFS,
    };
    let target_dbfs = spec.target_dbfs.unwrap_or(default_target);
    if !target_dbfs.is_finite() || !(-120.0..=0.0).contains(&target_dbfs) {
        return Err(format!(
            "{field}.target_dbfs must be finite and in [-120, 0]; got {target_dbfs}"
        ));
    }
    let max_gain = spec.max_gain.unwrap_or(NORMALIZE_MAX_GAIN);
    if !max_gain.is_finite() || max_gain <= 0.0 || max_gain > NORMALIZE_MAX_GAIN {
        return Err(format!(
            "{field}.max_gain must be finite and in (0, {NORMALIZE_MAX_GAIN}]; got {max_gain}"
        ));
    }
    let allow_attenuation = spec.allow_attenuation.unwrap_or(true);
    if windows.is_empty() {
        return Err(format!("{field}: at least one source window is required"));
    }
    let mut grouped: BTreeMap<std::path::PathBuf, Vec<(f64, f64)>> = BTreeMap::new();
    for &(path, start_sec, end_sec) in windows {
        if !start_sec.is_finite() || !end_sec.is_finite() || end_sec <= start_sec {
            return Err(format!(
                "{field}: source window must be finite and non-empty"
            ));
        }
        grouped
            .entry(path.to_path_buf())
            .or_default()
            .push((start_sec, end_sec));
    }
    let mut merged: Vec<(std::path::PathBuf, f64, f64)> = Vec::new();
    for (path, mut intervals) in grouped {
        intervals.sort_by(|left, right| left.0.total_cmp(&right.0));
        let mut iter = intervals.into_iter();
        let (mut start, mut end) = iter.next().expect("grouped window is non-empty");
        for (next_start, next_end) in iter {
            if next_start <= end + 1e-9 {
                end = end.max(next_end);
            } else {
                merged.push((path.clone(), start, end));
                start = next_start;
                end = next_end;
            }
        }
        merged.push((path, start, end));
    }
    let mut peak = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut measured_samples = 0u64;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut windows_json = Vec::new();
    for (path, start, end) in &merged {
        let (window_peak, window_rms, window_samples, window_rate, window_channels) =
            measure_wav_window(path, *start, *end)
                .map_err(|error| format!("{field} ({}): {error}", path.display()))?;
        peak = peak.max(window_peak);
        sum_sq += window_rms * window_rms * window_samples as f64;
        measured_samples += window_samples;
        sample_rate = window_rate;
        channels = window_channels;
        windows_json.push(json!({
            "path": path.to_string_lossy(),
            "start_sec": start,
            "end_sec": end,
        }));
    }
    if measured_samples == 0 {
        return Err(format!("{field}: source window contains no samples"));
    }
    let rms = (sum_sq / measured_samples as f64).sqrt();
    let (mode_name, measured_linear) = match mode {
        NormalizeMode::Peak => ("peak", peak),
        NormalizeMode::Rms => ("rms", rms),
    };
    let target_linear = 10f64.powf(f64::from(target_dbfs) / 20.0);
    let (gain, reason) = if measured_linear <= 1e-12 {
        (1.0_f64, "silence_no_gain")
    } else {
        let raw = target_linear / measured_linear;
        if !raw.is_finite() || raw <= 0.0 {
            return Err(format!("{field}: normalization produced an invalid gain"));
        }
        if !allow_attenuation && raw < 1.0 {
            (1.0, "attenuation_disabled")
        } else if raw > f64::from(max_gain) {
            (f64::from(max_gain), "max_gain_clamped")
        } else {
            (raw, "normalized")
        }
    };
    let gain32 = gain as f32;
    if !gain32.is_finite() || gain32 <= 0.0 {
        return Err(format!("{field}: normalization gain is not representable"));
    }
    let details = json!({
        "field": field,
        "mode": mode_name,
        "target_dbfs": target_dbfs,
        "measured_peak_linear": peak,
        "measured_peak_dbfs": dbfs(peak),
        "measured_rms_linear": rms,
        "measured_rms_dbfs": dbfs(rms),
        "measured_samples": measured_samples,
        "sample_rate": sample_rate,
        "channels": channels,
        "source_window_sec": if merged.len() == 1 {
            json!([merged[0].1, merged[0].2])
        } else {
            Value::Null
        },
        "source_windows": windows_json,
        "max_gain": max_gain,
        "allow_attenuation": allow_attenuation,
        "gain": gain,
        "computed_gain": if measured_linear <= 1e-12 { Value::Null } else { json!(target_linear / measured_linear) },
        "reason": reason,
    });
    Ok(NormalizationOutcome {
        gain: gain32,
        details,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::NormalizeMode;

    fn write_sine(path: &Path, amplitude: i16, seconds: f64) {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 8000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        let frames = (seconds * 8000.0) as usize;
        for i in 0..frames {
            let v = (i as f64 * 0.1).sin() * f64::from(amplitude);
            writer.write_sample(v as i16).unwrap();
        }
        writer.finalize().unwrap();
    }

    fn temp_wav(name: &str, amplitude: i16) -> (std::path::PathBuf, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "hfs_normalize_{}_{}_{}",
            name,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("audio.wav");
        write_sine(&path, amplitude, 0.5);
        (dir, path)
    }

    #[test]
    fn peak_normalization_scales_only_the_requested_window() {
        let (dir, path) = temp_wav("quiet", 1000);
        let spec = NormalizeSpec {
            mode: Some(NormalizeMode::Peak),
            target_dbfs: Some(-10.0),
            ..Default::default()
        };
        let outcome = normalize_window(&path, 0.0, 0.25, &spec, "normalize").unwrap();
        let expected = 10f64.powf(-10.0 / 20.0) / (1000.0 / 32767.0);
        assert!(
            (f64::from(outcome.gain) - expected).abs() < 0.05,
            "{} vs {expected}",
            outcome.gain
        );
        assert_eq!(outcome.details["reason"], "normalized");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn normalization_respects_max_gain_and_attenuation_policy() {
        let (dir, path) = temp_wav("quiet_max_gain", 100);
        let spec = NormalizeSpec {
            target_dbfs: Some(-1.0),
            max_gain: Some(2.0),
            ..Default::default()
        };
        let outcome = normalize_window(&path, 0.0, 0.5, &spec, "normalize").unwrap();
        assert_eq!(outcome.gain, 2.0);
        assert_eq!(outcome.details["reason"], "max_gain_clamped");

        let mut no_boost = spec.clone();
        no_boost.max_gain = None;
        no_boost.target_dbfs = Some(-60.0);
        no_boost.allow_attenuation = Some(false);
        let outcome = normalize_window(&path, 0.0, 0.5, &no_boost, "normalize").unwrap();
        assert_eq!(outcome.gain, 1.0);
        assert_eq!(outcome.details["reason"], "attenuation_disabled");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn normalize_windows_uses_the_union_and_shares_one_gain() {
        let (dir, loud) = temp_wav("loud", 1000);
        let quiet = dir.join("quiet.wav");
        write_sine(&quiet, 100, 0.5);
        let spec = NormalizeSpec {
            target_dbfs: Some(-10.0),
            ..Default::default()
        };
        let outcome = normalize_windows(
            &[(&loud, 0.0, 0.25), (&quiet, 0.0, 0.25)],
            &spec,
            "normalize",
        )
        .unwrap();
        let expected = 10f64.powf(-10.0 / 20.0) / (1000.0 / 32767.0);
        assert!(
            (f64::from(outcome.gain) - expected).abs() < 0.05,
            "{} vs {expected}",
            outcome.gain
        );
        assert_eq!(outcome.details["source_window_sec"], Value::Null);
        assert_eq!(
            outcome.details["source_windows"].as_array().unwrap().len(),
            2
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
