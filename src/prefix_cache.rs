//  mq-bridge-onnx
//  © Copyright 2026, by Marco Mengelkoch
//  Licensed under MIT OR Apache-2.0, see LICENSE file for more details
//  git clone https://github.com/marcomq/mq-bridge-onnx

//! KV cache values on disk, so that task `generate` resumes a known prompt prefix.
//! They are kept in blocks of [`BLOCK`] tokens that never change. A block's key
//! covers the model and all tokens up to its end, so prompts share their common
//! blocks. Neither keys nor contents depend on where the model or the folder is.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, BufReader, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, bail};
use sha2::{Digest, Sha256};

/// How many tokens' cache values are stored together. The test model is short.
pub(crate) const BLOCK: usize = if cfg!(test) { 4 } else { 64 };
/// Names the file format; a change makes all older blocks unknown.
const FORMAT: &[u8; 8] = b"MQBKV001";
const HASH: usize = 32;
/// How long another process may take to write a block.
const ABANDONED: Duration = Duration::from_secs(60 * 60);

pub(crate) type Key = [u8; HASH];

#[derive(Debug)]
pub(crate) struct PrefixCache {
    folder: PathBuf,
    /// Most bytes of all blocks; other processes may add to them unnoticed.
    limit: u64,
    size: Mutex<u64>,
    fingerprint: Key,
}

impl PrefixCache {
    /// Creates `folder` if needed and reads the whole model once. `layout` names
    /// what else the values depend on.
    pub(crate) fn open(
        folder: &str,
        limit: u64,
        model: &str,
        layout: &str,
    ) -> anyhow::Result<Self> {
        let folder = PathBuf::from(folder);
        let failed = || format!("`slot_save_path` '{}'", folder.display());
        create_private(&folder).with_context(failed)?;
        let model_folder = folder_of(Path::new(model));
        if folder.canonicalize().with_context(failed)? == model_folder.canonicalize()? {
            bail!(
                "`slot_save_path` '{}' is the model's own folder; give one of its own",
                folder.display()
            );
        }
        let started = Instant::now();
        let fingerprint = fingerprint(Path::new(model), layout)
            .with_context(|| format!("cannot read the files of model '{model}'"))?;
        tracing::info!(
            model,
            "hashed the model's files for `slot_save_path` in {} ms",
            started.elapsed().as_millis()
        );
        let size = prune(&folder, limit).with_context(failed)?;
        Ok(Self {
            folder,
            limit,
            size: Mutex::new(size),
            fingerprint,
        })
    }

    /// The keys of the full blocks of `tokens`.
    pub(crate) fn keys(&self, tokens: &[u32]) -> Vec<Key> {
        let mut key = self.fingerprint;
        let (blocks, _) = tokens.as_chunks::<BLOCK>();
        blocks
            .iter()
            .map(|block| {
                let mut hash = Sha256::new();
                hash.update(key);
                for token in block {
                    hash.update(token.to_le_bytes());
                }
                key = hash.finalize().into();
                key
            })
            .collect()
    }

    /// The `len` values stored as `key`. A damaged file is deleted.
    pub(crate) fn read(&self, key: &Key, len: usize) -> Option<Vec<f32>> {
        let path = self.path(key);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) => {
                if e.kind() != ErrorKind::NotFound {
                    tracing::warn!(path = %path.display(), "cannot read a stored prompt block: {e}");
                }
                return None;
            }
        };
        let values = decode(key, &bytes, len);
        if values.is_none() {
            tracing::warn!(path = %path.display(), "deleting a damaged prompt block");
            if fs::remove_file(&path).is_ok() {
                let mut size = self.lock();
                *size = size.saturating_sub(bytes.len() as u64);
            }
        }
        values
    }

    /// Stores `values` as `key`, or marks the block as used if it is stored
    /// already. Blocks used last are deleted last, so a prompt's first block, which
    /// the others are useless without, should come last.
    pub(crate) fn write(&self, key: &Key, values: impl FnOnce() -> Vec<f32>) {
        let path = self.path(key);
        let marked = File::options()
            .write(true)
            .open(&path)
            .and_then(|file| file.set_modified(SystemTime::now()));
        let stored = match marked {
            Err(e) if e.kind() == ErrorKind::NotFound => self.add(key, &path, &values()),
            other => other,
        };
        if let Err(e) = stored {
            tracing::warn!(path = %path.display(), "cannot store a prompt block: {e}");
        }
    }

    fn add(&self, key: &Key, path: &Path, values: &[f32]) -> io::Result<()> {
        let bytes = encode(key, values);
        // Such a block would be deleted right away, with all others.
        if bytes.len() as u64 > self.limit {
            return Ok(());
        }
        // The time keeps names apart that containers with the same process ID pick.
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let temporary = path.with_extension(format!(
            "{}-{}-{}.tmp",
            std::process::id(),
            now.unwrap_or_default().as_nanos(),
            COUNT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut options = File::options();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        // Not synced to disk: the checksum finds blocks a crash cut short. The file
        // system's own time may lag behind the one `write` marks used blocks with.
        let written = options
            .open(&temporary)
            .and_then(|mut file| {
                file.write_all(&bytes)?;
                file.set_modified(SystemTime::now())
            })
            .and_then(|()| fs::rename(&temporary, path));
        if let Err(e) = written {
            let _ = fs::remove_file(&temporary);
            return Err(e);
        }
        let mut size = self.lock();
        *size += bytes.len() as u64;
        if *size > self.limit {
            *size = prune(&self.folder, self.limit)?;
        }
        Ok(())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, u64> {
        self.size.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn path(&self, key: &Key) -> PathBuf {
        let hex: String = key.iter().map(|byte| format!("{byte:02x}")).collect();
        self.folder.join(hex + ".kv")
    }
}

fn create_private(folder: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder.create(folder)
}

fn folder_of(file: &Path) -> &Path {
    match file.parent() {
        Some(folder) if folder != Path::new("") => folder,
        _ => Path::new("."),
    }
}

/// Covers the model file, the files it names as its weights and all files next to
/// it that are no models themselves. Neither the model's folder nor times count, so
/// a copy of the model has the same fingerprint.
fn fingerprint(model: &Path, layout: &str) -> io::Result<Key> {
    let folder = folder_of(model);
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "onnx") && path.is_file() {
            files.insert(entry.file_name(), path);
        }
    }
    // ONNX Runtime's own format is no protobuf.
    if model.extension().is_none_or(|e| e != "ort") {
        for location in external_data(model)? {
            let path = folder.join(&location);
            // ONNX Runtime has opened the model, so it does not need a missing file.
            if path.is_file() {
                files.insert(location.into(), path);
            }
        }
    }
    let name = model.file_name().unwrap_or_default();
    files.insert(name.to_os_string(), model.to_path_buf());
    let mut hash = Sha256::new();
    hash.update(FORMAT);
    let mut add = |part: &[u8]| {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part);
    };
    add(env!("CARGO_PKG_VERSION").as_bytes());
    add(std::env::consts::ARCH.as_bytes());
    add(&(BLOCK as u64).to_le_bytes());
    add(layout.as_bytes());
    for (name, file) in files {
        add(name.as_encoded_bytes());
        add(&hash_of(&file)?);
    }
    Ok(hash.finalize().into())
}

/// The locations of the model's external data, as the model gives them.
fn external_data(model: &Path) -> io::Result<BTreeSet<String>> {
    let file = File::open(model)?;
    let end = file.metadata()?.len();
    let mut found = BTreeSet::new();
    let mut reader = OnnxReader {
        file: BufReader::new(file),
        at: 0,
    };
    reader.locations(Message::Model, end, &mut found)?;
    Ok(found)
}

/// The protobuf messages of an ONNX file that lead to the places of external data.
#[derive(Clone, Copy)]
enum Message {
    Model,
    Graph,
    Function,
    Node,
    Attribute,
    SparseTensor,
    Tensor,
    ExternalData,
}

impl Message {
    /// The message in the given field, unless it leads to no external data.
    fn child(self, field: u64) -> Option<Self> {
        Some(match (self, field) {
            (Self::Model, 7) | (Self::Attribute, 6 | 11) => Self::Graph,
            (Self::Model, 25) => Self::Function,
            (Self::Graph, 1) | (Self::Function, 7) => Self::Node,
            (Self::Node, 5) | (Self::Function, 11) => Self::Attribute,
            (Self::Graph, 15) | (Self::Attribute, 22 | 23) => Self::SparseTensor,
            (Self::Graph, 5) | (Self::Attribute, 5 | 10) | (Self::SparseTensor, 1 | 2) => {
                Self::Tensor
            }
            (Self::Tensor, 13) => Self::ExternalData,
            _ => return None,
        })
    }
}

/// Skips the weights in a model file, which may not fit into memory.
struct OnnxReader {
    file: BufReader<File>,
    at: u64,
}

impl OnnxReader {
    /// Adds the locations in the `message` that ends at `end` to `found`.
    fn locations(
        &mut self,
        message: Message,
        end: u64,
        found: &mut BTreeSet<String>,
    ) -> io::Result<()> {
        let invalid = || io::Error::new(ErrorKind::InvalidData, "the ONNX model file is damaged");
        let (mut key, mut value) = (String::new(), String::new());
        while self.at < end {
            let tag = self.varint()?;
            let (field, kind) = (tag >> 3, tag & 7);
            let len = match kind {
                0 => {
                    self.varint()?;
                    0
                }
                1 => 8,
                2 => self.varint()?,
                5 => 4,
                _ => return Err(invalid()),
            };
            let stop = self.at.checked_add(len).filter(|stop| *stop <= end);
            let stop = stop.ok_or_else(invalid)?;
            match (message, field, message.child(field)) {
                (_, _, Some(child)) if kind == 2 => self.locations(child, stop, found)?,
                (Message::ExternalData, 1 | 2, _) if kind == 2 => {
                    let text = if field == 1 { &mut key } else { &mut value };
                    text.clear();
                    self.file.by_ref().take(len).read_to_string(text)?;
                }
                _ => {
                    let len = i64::try_from(len).map_err(|_| invalid())?;
                    self.file.seek_relative(len)?;
                }
            }
            self.at = stop;
        }
        if key == "location" {
            found.insert(value);
        }
        Ok(())
    }

    fn varint(&mut self) -> io::Result<u64> {
        let mut value = 0;
        for shift in (0..64).step_by(7) {
            let mut byte = [0];
            self.file.read_exact(&mut byte)?;
            self.at += 1;
            value |= u64::from(byte[0] & 127) << shift;
            if byte[0] < 128 {
                return Ok(value);
            }
        }
        Err(ErrorKind::InvalidData.into())
    }
}

fn hash_of(file: &Path) -> io::Result<Key> {
    let (mut file, mut hash) = (File::open(file)?, Sha256::new());
    let mut buffer = vec![0; 1 << 20];
    loop {
        match file.read(&mut buffer) {
            Ok(0) => return Ok(hash.finalize().into()),
            Ok(read) => hash.update(&buffer[..read]),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
}

/// The format, the little-endian values and a checksum, which finds damage only.
fn encode(key: &Key, values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(FORMAT.len() + values.len() * 4 + HASH);
    bytes.extend_from_slice(FORMAT);
    bytes.extend(values.iter().flat_map(|x| x.to_le_bytes()));
    let checksum = checksum(key, &bytes);
    bytes.extend_from_slice(&checksum);
    bytes
}

fn decode(key: &Key, bytes: &[u8], len: usize) -> Option<Vec<f32>> {
    let (content, sum) = bytes.split_last_chunk::<HASH>()?;
    let (values, rest) = content.strip_prefix(FORMAT)?.as_chunks::<4>();
    let whole = rest.is_empty() && values.len() == len && checksum(key, content) == *sum;
    whole.then(|| values.iter().map(|x| f32::from_le_bytes(*x)).collect())
}

fn checksum(key: &Key, content: &[u8]) -> Key {
    Sha256::new()
        .chain_update(key)
        .chain_update(content)
        .finalize()
        .into()
}

/// If the blocks take more than `limit` bytes, deletes those not used for longest,
/// down to 90 % of it so that this is rare. Returns the bytes left.
fn prune(folder: &Path, limit: u64) -> io::Result<u64> {
    let (mut blocks, mut size) = (Vec::new(), 0);
    for entry in fs::read_dir(folder)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some((key, kind)) = name.to_str().and_then(|name| name.split_once('.')) else {
            continue;
        };
        let ours = key.len() == 2 * HASH && key.bytes().all(|c| c.is_ascii_hexdigit());
        // Another process may have deleted it meanwhile.
        let Some(data) = entry.metadata().ok().filter(|data| ours && data.is_file()) else {
            continue;
        };
        let used = data.modified()?;
        if kind == "kv" {
            size += data.len();
            blocks.push((used, data.len(), entry.path()));
        } else if kind.ends_with(".tmp") && used.elapsed().is_ok_and(|age| age > ABANDONED) {
            let _ = fs::remove_file(entry.path());
        }
    }
    if size <= limit {
        return Ok(size);
    }
    blocks.sort();
    for (_, len, path) in blocks {
        if size <= limit / 10 * 9 {
            break;
        }
        match fs::remove_file(&path) {
            Err(e) if e.kind() != ErrorKind::NotFound => {
                tracing::warn!(path = %path.display(), "cannot delete a prompt block: {e}");
            }
            _ => size -= len,
        }
    }
    Ok(size)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty folder for one test, deleted at its end.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let name = format!("mqb_prefix_{name}_{}", std::process::id());
            let folder = std::env::temp_dir().join(name);
            let _ = fs::remove_dir_all(&folder);
            fs::create_dir_all(folder.join("model")).unwrap();
            fs::write(folder.join("model/model.onnx"), "").unwrap();
            fs::write(folder.join("model/model.onnx.data"), "weights").unwrap();
            Self(folder)
        }

        fn model(&self) -> PathBuf {
            self.0.join("model/model.onnx")
        }

        fn open(&self, limit: u64) -> PrefixCache {
            let blocks = self.0.join("blocks");
            let model = self.model();
            PrefixCache::open(blocks.to_str().unwrap(), limit, model.to_str().unwrap(), "").unwrap()
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_key_covers_all_tokens_up_to_its_block() {
        let folder = Folder::new("keys");
        let cache = folder.open(1000);
        let keys = cache.keys(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(keys.len(), 2, "full blocks only");
        assert_eq!(keys[..1], cache.keys(&[1, 2, 3, 4, 5, 6, 7]));
        let later = cache.keys(&[1, 2, 3, 4, 5, 6, 7, 0]);
        assert_eq!(keys[0], later[0]);
        assert_ne!(keys[1], later[1]);
        let earlier = cache.keys(&[0, 2, 3, 4, 5, 6, 7, 8]);
        assert!(keys.iter().zip(&earlier).all(|(a, b)| a != b));
    }

    #[test]
    fn the_fingerprint_covers_the_weights_but_not_their_place_or_time() {
        let (a, b) = (Folder::new("here"), Folder::new("there"));
        let old = SystemTime::now() - Duration::from_secs(1000);
        let weights = b.0.join("model/model.onnx.data");
        let file = File::options().write(true).open(&weights).unwrap();
        file.set_modified(old).unwrap();
        let of = |folder: &Folder, layout| fingerprint(&folder.model(), layout).unwrap();
        assert_eq!(of(&a, "x"), of(&b, "x"));
        assert_ne!(of(&a, "x"), of(&b, "y"));
        fs::write(b.0.join("model/other.onnx"), "another model").unwrap();
        assert_eq!(of(&a, "x"), of(&b, "x"));
        fs::write(&weights, "WEIGHTS").unwrap();
        file.set_modified(old).unwrap();
        assert_ne!(of(&a, "x"), of(&b, "x"));
    }

    /// A protobuf field that holds bytes, here fewer than 128.
    fn field(number: u8, content: &[u8]) -> Vec<u8> {
        [&[number << 3 | 2, content.len() as u8], content].concat()
    }

    #[test]
    fn the_fingerprint_covers_weights_of_any_name_and_folder() {
        let folder = Folder::new("external");
        let tensor = |location: &str| {
            let place = [field(1, b"location"), field(2, location.as_bytes())].concat();
            // Its dims, inline data, offset and place.
            let offset = [field(1, b"offset"), field(2, b"4096")].concat();
            [
                vec![8, 2],
                field(9, &[255; 40]),
                field(13, &offset),
                field(13, &place),
            ]
            .concat()
        };
        // One weight is an initializer, the other a node's attribute.
        let node = field(1, &field(5, &field(5, &tensor("parts/b.bin"))));
        let graph = [field(5, &tensor("a.onnx")), node].concat();
        let graph = [&[7 << 3 | 2, graph.len() as u8 | 128, 1], &graph[..]].concat();
        fs::write(folder.model(), [vec![8, 8], graph].concat()).unwrap();
        let found = external_data(&folder.model()).unwrap();
        assert_eq!(found.iter().collect::<Vec<_>>(), ["a.onnx", "parts/b.bin"]);

        let model = folder.0.join("model");
        fs::create_dir(model.join("parts")).unwrap();
        let mut seen = vec![fingerprint(&folder.model(), "").unwrap()];
        for (file, content) in [
            ("a.onnx", "1"),
            ("a.onnx", "2"),
            ("parts/b.bin", "1"),
            ("parts/b.bin", "2"),
        ] {
            fs::write(model.join(file), content).unwrap();
            let now = fingerprint(&folder.model(), "").unwrap();
            assert!(!seen.contains(&now), "{file}");
            seen.push(now);
        }
        for unrelated in ["other.onnx", "parts/other.bin"] {
            fs::write(model.join(unrelated), "another").unwrap();
            let now = fingerprint(&folder.model(), "").unwrap();
            assert_eq!(seen.last(), Some(&now), "{unrelated}");
        }
        let whole = fs::read(folder.model()).unwrap();
        fs::write(folder.model(), &whole[..whole.len() - 1]).unwrap();
        assert!(fingerprint(&folder.model(), "").is_err(), "cut off");
    }

    #[test]
    fn values_come_back_unchanged_and_damage_is_a_miss() {
        let folder = Folder::new("damage");
        let cache = folder.open(1000);
        let values = [0.1, -2.5, f32::MIN_POSITIVE];
        let key = cache.keys(&[1, 2, 3, 4])[0];
        assert_eq!(cache.read(&key, 3), None);
        let path = cache.path(&key);
        type Damage = fn(&mut Vec<u8>);
        let damages: [Damage; 3] = [
            |bytes| bytes[10] ^= 1,
            |bytes| bytes.truncate(20),
            |bytes| bytes.clear(),
        ];
        for damage in damages {
            cache.write(&key, || values.to_vec());
            assert_eq!(cache.read(&key, 3).unwrap(), values);
            let mut bytes = fs::read(&path).unwrap();
            damage(&mut bytes);
            fs::write(&path, bytes).unwrap();
            assert_eq!(cache.read(&key, 3), None);
            assert!(!path.exists());
        }
    }

    #[test]
    fn the_limit_deletes_the_blocks_not_used_for_longest() {
        let folder = Folder::new("limit");
        // A block of one value takes 44 bytes.
        let cache = folder.open(140);
        let foreign = folder.0.join("blocks/notes.kv");
        fs::write(&foreign, [0; 1000]).unwrap();
        let keys: Vec<Key> = (0..4).map(|t| cache.keys(&[t; BLOCK])[0]).collect();
        let abandoned = cache.path(&keys[0]).with_extension("1-2-3.tmp");
        fs::write(&abandoned, "").unwrap();
        for (age, key) in [(30, 0), (20, 1), (10, 2)] {
            cache.write(&keys[key], || vec![1.0]);
            let file = File::options().write(true).open(cache.path(&keys[key]));
            let used = SystemTime::now() - Duration::from_secs(age);
            file.unwrap().set_modified(used).unwrap();
        }
        // Using the oldest one makes the second the oldest.
        cache.write(&keys[0], || unreachable!("stored already"));
        cache.write(&keys[3], || vec![1.0]);
        let left = keys.iter().map(|key| cache.read(key, 1).is_some());
        assert_eq!(left.collect::<Vec<_>>(), [true, false, false, true]);
        assert_eq!(*cache.lock(), 88);
        assert!(foreign.exists() && abandoned.exists());

        let file = File::options().write(true).open(&abandoned).unwrap();
        file.set_modified(SystemTime::now() - 2 * ABANDONED)
            .unwrap();
        assert_eq!(*folder.open(50).lock(), 44);
        assert!(cache.read(&keys[3], 1).is_some(), "used last");
        assert!(foreign.exists() && !abandoned.exists());
    }

    #[test]
    fn the_models_own_folder_is_refused() {
        let folder = Folder::new("own");
        let model = folder.model();
        let own = model.parent().unwrap().to_str().unwrap();
        let error = PrefixCache::open(own, 1000, model.to_str().unwrap(), "").unwrap_err();
        assert!(error.to_string().contains("own folder"), "{error}");
        let inside = format!("{own}/blocks");
        PrefixCache::open(&inside, 1000, model.to_str().unwrap(), "").unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn only_the_owner_may_read_the_blocks() {
        use std::os::unix::fs::PermissionsExt;
        let folder = Folder::new("mode");
        let cache = folder.open(1000);
        let key = cache.keys(&[1, 2, 3, 4])[0];
        cache.write(&key, || vec![1.0]);
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&cache.folder), 0o700);
        assert_eq!(mode(&cache.path(&key)), 0o600);
    }
}
