//! What the sources of the metrics say their scores mean.
//!
//! Only descriptions that a metric's authors or a standard have published are here,
//! each with its source. A metric without any says so. `--interpret`, the listing,
//! and the tables in the README, which a test compares, are all made from
//! [`MetricDef::scale`](crate::MetricDef::scale).

/// Which scores a published description is for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum At {
    /// Every score below this one, which itself is not included.
    Below(f64),
    /// This score only. The source says nothing about the ones around it.
    Exactly(f64),
}

/// A description that a source gives to some scores.
#[derive(Debug)]
pub struct Band {
    pub at: At,
    /// The name the source gives to this quality.
    pub label: &'static str,
    /// What else the source says of it, or empty.
    pub detail: &'static str,
}

/// What is published about the meaning of a metric's scores.
#[derive(Debug)]
pub enum Scale {
    /// Descriptions, from the lowest score to the highest.
    Published {
        bands: &'static [Band],
        source: &'static str,
    },
    /// No description that applies to the score `iqa` computes, and why.
    None(&'static str),
}

const fn band(at: At, label: &'static str, detail: &'static str) -> Band {
    Band { at, label, detail }
}

/// The README of the version in `third_party/ssimulacra2`. It gives points, not ranges.
pub const SSIMULACRA2: Scale = Scale::Published {
    bands: &[
        band(
            At::Below(0.0),
            "extremely low quality",
            "very strong distortion",
        ),
        band(
            At::Exactly(10.0),
            "very low quality",
            "very obvious and annoying artifacts",
        ),
        band(
            At::Exactly(30.0),
            "low quality",
            "obvious and annoying artifacts",
        ),
        band(
            At::Exactly(50.0),
            "medium quality",
            "slightly annoying artifacts",
        ),
        band(
            At::Exactly(70.0),
            "high quality",
            "artifacts are perceptible, but not annoying",
        ),
        band(
            At::Exactly(80.0),
            "very high quality",
            "an average observer notices no distortion side by side at 1:1",
        ),
        band(
            At::Exactly(85.0),
            "excellent quality",
            "an average observer notices no distortion in place at 1:1",
        ),
        band(
            At::Exactly(90.0),
            "visually lossless",
            "an average observer notices no distortion in a flicker test at 1:1",
        ),
        band(At::Exactly(100.0), "mathematically lossless", ""),
    ],
    source: "https://github.com/cloudinary/ssimulacra2/blob/81feacf6a5b0bbd7ec11b4a881a4615033ab0b10/README.md#usage",
};

/// The header of the authors' program, which returns 100000 where `iqa` returns infinity.
pub const PSNR_HVS_M: Scale = Scale::Published {
    bands: &[band(
        At::Exactly(f64::INFINITY),
        "visually indistinguishable",
        "",
    )],
    source: "https://web.archive.org/web/20240719160746/https://ponomarenko.info/psnrhvsm.m",
};

/// libjxl's `butteraugli.h` describes scores around `kButteraugliGood` and
/// `kButteraugliBad`, but its score is the maximum of the difference map.
pub const BUTTERAUGLI: Scale =
    Scale::None("libjxl's thresholds are for the maximum norm, and this is a mean of three norms");

/// The README of ColorVideoVDP describes the ends of the scale. In between it only says what
/// a difference of two scores means.
pub const CVVDP: Scale = Scale::Published {
    bands: &[
        band(
            At::Below(0.0),
            "very strong distortion",
            "as between two unrelated images",
        ),
        band(At::Exactly(10.0), "no difference", ""),
    ],
    source: "https://github.com/gfxdisp/ColorVideoVDP/blob/\
             4883a8b2a251f1a82c5a7e1d5878e5dc239ec4c8/README.md",
};

pub const PSNR: Scale = Scale::None("no standard that gives any was found");
pub const SSIM: Scale = Scale::None("the authors' paper and page give none");
pub const DSSIM: Scale = Scale::None("it is derived from SSIM, whose authors give none");
pub const MS_SSIM: Scale = Scale::None("the authors' paper gives none");
pub const IW_SSIM: Scale = Scale::None("the authors' paper and page give none");
pub const CIEDE2000: Scale =
    Scale::None("none was found, but the text of the standard, ISO/CIE 11664-6, was not available");
/// BT.2124-0, annex 1: "a value of 1 indicates the potential of a just noticeable
/// colour difference", but of two colors.
pub const DELTA_E_ITP: Scale =
    Scale::None("BT.2124 describes the difference of two colors, and this is the mean of many");
pub const PU21_PSNR: Scale = Scale::None("the authors' paper and code give none");
pub const PU21_SSIM: Scale = PU21_PSNR;

impl At {
    /// The scores in words, such as for a table.
    fn describe(self) -> String {
        match self {
            Self::Below(limit) => format!("below {limit}"),
            Self::Exactly(f64::INFINITY) => "infinite".into(),
            Self::Exactly(score) => score.to_string(),
        }
    }
}

impl Band {
    /// The whole description.
    fn describe(&self) -> String {
        match self.detail {
            "" => self.label.into(),
            detail => format!("{}: {detail}", self.label),
        }
    }

    fn contains(&self, score: f64) -> bool {
        match self.at {
            At::Below(limit) => score < limit,
            At::Exactly(value) => score == value,
        }
    }

    /// Whether every score of the band is lower than `score`, which is not in it.
    fn is_below(&self, score: f64) -> bool {
        match self.at {
            At::Below(limit) => limit <= score,
            At::Exactly(value) => value < score,
        }
    }
}

impl Scale {
    /// What the source says about `score`, or that it says nothing. `None` if the score
    /// is undefined.
    ///
    /// A score between two that the source describes is said to be that, because the
    /// source does not say where one description ends and the next begins.
    pub fn interpret(&self, score: f64) -> Option<String> {
        if score.is_nan() {
            return None;
        }
        let Self::Published { bands, .. } = self else {
            return Some("no published interpretation".into());
        };
        if let Some(band) = bands.iter().find(|band| band.contains(score)) {
            return Some(band.label.into());
        }
        let above = bands.partition_point(|band| band.is_below(score));
        let name = |band: &Band| format!("{} ({})", band.label, band.at.describe());
        Some(match (above.checked_sub(1), bands.get(above)) {
            (Some(below), Some(above)) => {
                format!("between {} and {}", name(&bands[below]), name(above))
            }
            _ => "not described by the source".into(),
        })
    }

    /// The lines that list what is published.
    pub fn listing(&self) -> Vec<String> {
        match self {
            Self::Published { bands, source } => bands
                .iter()
                .map(|band| format!("{:<9} {}", band.at.describe(), band.describe()))
                .chain([format!("source: {source}")])
                .collect(),
            Self::None(reason) => vec![format!("no published interpretation: {reason}")],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::METRICS;

    fn interpret(scale: &Scale, score: f64) -> String {
        scale.interpret(score).unwrap()
    }

    #[test]
    fn ssimulacra2_describes_exactly_the_scores_its_source_does() {
        for (score, label) in [
            (f64::NEG_INFINITY, "extremely low quality"),
            (-f64::MIN_POSITIVE, "extremely low quality"),
            (10.0, "very low quality"),
            (30.0, "low quality"),
            (50.0, "medium quality"),
            (70.0, "high quality"),
            (80.0, "very high quality"),
            (85.0, "excellent quality"),
            (90.0, "visually lossless"),
            (100.0, "mathematically lossless"),
        ] {
            assert_eq!(interpret(&SSIMULACRA2, score), label, "{score}");
        }
    }

    #[test]
    fn a_score_next_to_a_described_one_is_between_two() {
        let points = [
            "extremely low quality (below 0)",
            "very low quality (10)",
            "low quality (30)",
            "medium quality (50)",
            "high quality (70)",
            "very high quality (80)",
            "excellent quality (85)",
            "visually lossless (90)",
            "mathematically lossless (100)",
        ];
        let ends = [0.0, 10.0, 30.0, 50.0, 70.0, 80.0, 85.0, 90.0, 100.0_f64];
        for i in 0..8 {
            let expected = format!("between {} and {}", points[i], points[i + 1]);
            // Zero is not negative, so the first description does not include it.
            let first = if i == 0 { 0.0 } else { ends[i].next_up() };
            for score in [
                first,
                f64::midpoint(first, ends[i + 1]),
                ends[i + 1].next_down(),
            ] {
                assert_eq!(interpret(&SSIMULACRA2, score), expected, "{score}");
            }
        }
        assert_eq!(interpret(&SSIMULACRA2, -0.0), interpret(&SSIMULACRA2, 0.0));
        // The metric does not go there, and neither does the source.
        for score in [100.0_f64.next_up(), f64::INFINITY] {
            assert_eq!(
                interpret(&SSIMULACRA2, score),
                "not described by the source"
            );
        }
    }

    #[test]
    fn psnr_hvs_m_describes_only_an_infinite_score() {
        assert_eq!(
            interpret(&PSNR_HVS_M, f64::INFINITY),
            "visually indistinguishable"
        );
        for score in [f64::NEG_INFINITY, 0.0, 50.0, f64::MAX] {
            assert_eq!(interpret(&PSNR_HVS_M, score), "not described by the source");
        }
    }

    #[test]
    fn a_metric_without_bands_says_so_and_an_undefined_score_has_none() {
        for def in METRICS {
            assert_eq!(def.scale.interpret(f64::NAN), None);
            if let Scale::None(reason) = def.scale {
                assert!(!reason.is_empty());
                for score in [f64::NEG_INFINITY, 0.0, 1.0, f64::INFINITY] {
                    assert_eq!(interpret(def.scale, score), "no published interpretation");
                }
            }
        }
    }

    #[test]
    fn every_scale_has_a_source_and_ascends() {
        for def in METRICS {
            let Scale::Published { bands, source } = def.scale else {
                continue;
            };
            assert!(source.starts_with("https://"), "{}", def.name);
            assert!(!bands.is_empty(), "{}", def.name);
            let start = |band: &Band| match band.at {
                At::Below(value) | At::Exactly(value) => value,
            };
            assert!(
                bands.is_sorted_by(|a, b| start(a) < start(b)),
                "{}",
                def.name
            );
        }
    }

    #[test]
    fn listing_names_the_source_or_the_reason() {
        let lines = SSIMULACRA2.listing();
        assert_eq!(lines.len(), 10);
        assert_eq!(
            lines[0],
            "below 0   extremely low quality: very strong distortion"
        );
        assert_eq!(lines[8], "100       mathematically lossless");
        assert!(lines[9].starts_with("source: https://github.com/cloudinary/ssimulacra2/"));
        assert_eq!(
            PSNR_HVS_M.listing()[0],
            "infinite  visually indistinguishable"
        );
        assert_eq!(
            SSIM.listing(),
            ["no published interpretation: the authors' paper and page give none"]
        );
    }

    /// A Markdown table with padded columns. The first row is the header.
    fn table<const N: usize>(rows: &[[String; N]]) -> String {
        let width = |column: usize| rows.iter().map(|row| row[column].chars().count()).max();
        let widths: [usize; N] = std::array::from_fn(|column| width(column).unwrap());
        let rule = std::array::from_fn(|column| "-".repeat(widths[column]));
        let (header, body) = rows.split_first().unwrap();
        let mut out = String::new();
        for row in [header, &rule].into_iter().chain(body) {
            for (cell, width) in row.iter().zip(widths) {
                out += &format!("| {cell:<width$} ");
            }
            out += "|\n";
        }
        out
    }

    #[test]
    fn readme_has_the_same_tables() {
        let mut published = vec![["Metric", "Score", "Published description"].map(String::from)];
        let mut links = Vec::new();
        let mut none = vec![["Metric", "Why no description is shown"].map(String::from)];
        for def in METRICS {
            let name = format!("`{}`", def.name);
            match def.scale {
                Scale::Published { bands, source } => {
                    links.push(format!("[{name}]({source})"));
                    published.extend(
                        bands
                            .iter()
                            .map(|band| [name.clone(), band.at.describe(), band.describe()]),
                    )
                }
                Scale::None(reason) => none.push([name, (*reason).into()]),
            }
        }
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../README.md");
        let readme = std::fs::read_to_string(path).unwrap().replace('\r', "");
        for table in [table(&published), table(&none)] {
            assert!(
                readme.contains(&format!("\n\n{table}\n")),
                "README.md must have this table:\n\n{table}"
            );
        }
        for link in links {
            assert!(
                readme.contains(&link),
                "README.md must have the link {link}"
            );
        }
    }
}
