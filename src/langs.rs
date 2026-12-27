//! Languages, writing systems and the model each one needs.
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Deserialize)]
pub struct Pack {
    pub key: String,
    pub title: String,
    pub detail: String,
    /// Name of the weight file inside the downloaded zip.
    pub filename: String,
    pub url: String,
    pub md5: String,
    pub mb: f64,
    #[serde(default)]
    pub gen: Option<u8>,
    #[serde(default)]
    pub characters: String,
    #[serde(default)]
    pub symbols: String,
}

#[derive(Deserialize, Serialize, Clone)]
pub struct Script {
    pub name: String,
    pub langs: Vec<String>,
    pub default: Vec<String>,
    pub auto: Vec<String>,
    pub rtl: bool,
    pub no_space: bool,
    pub pack: String,
}

impl Script {
    pub fn short(&self) -> &str {
        self.name.split(" (").next().unwrap_or(&self.name)
    }
    /// The recognition model for a choice of languages in this script.
    pub fn pack_for<'a>(&'a self, langs: &[String]) -> &'a str {
        if langs.len() == 1 && langs[0] == "en" {
            "english_g2"
        } else {
            &self.pack
        }
    }
}

#[derive(Deserialize)]
pub struct Table {
    pub packs: Vec<Pack>,
    pub scripts: Vec<Script>,
    pub names: HashMap<String, String>,
    pub chars: HashMap<String, String>,
}

pub fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| serde_json::from_str(include_str!("../assets/langs.json")).expect("langs.json is valid"))
}

pub fn pack(key: &str) -> Option<&'static Pack> {
    table().packs.iter().find(|p| p.key == key)
}
