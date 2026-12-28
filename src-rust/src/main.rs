use anyhow::{Context, Result};
use bip39::{Language, Mnemonic};
use bitcoin::address::{Address, NetworkChecked, NetworkUnchecked};
use bitcoin::bip32::{DerivationPath, Xpriv};
use bitcoin::hashes::{sha256, Hash};
use bitcoin::secp256k1::Secp256k1;
use bitcoin::{Network, PublicKey};
use clap::Parser;
use itertools::Itertools;
use rayon::prelude::*;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[cfg(feature = "gpu")]
mod candidates;
#[cfg(feature = "gpu")]
mod gpu;

#[derive(Parser, Debug)]
#[command(about = "Try permutations of BIP-39 words (10-12) to match a BTC legacy address. \
Missing words (when 10 or 11 are given) are filled from the 2048-word BIP-39 list.", version)]
struct Args {
    /// Target legacy Bitcoin address (Base58, starting with '1').
    /// Optional only when --selftest is given.
    target_address: Option<String>,

    /// 10, 11, or 12 words (unordered or partially ordered). Missing words are
    /// completed from the BIP-39 wordlist.
    words: Vec<String>,

    /// BIP-39 wordlist language (english, portuguese, spanish, french, italian, czech, korean, japanese, chinese-simplified, chinese-traditional)
    #[arg(long, short, default_value = "english")]
    language: String,

    /// Number of threads to use (defaults to number of CPU cores)
    #[arg(long, short, default_value_t = 0)]
    threads: usize,

    /// Leave this many CPU cores free for other work (e.g. --reserve 2 on an
    /// 8-core machine uses 6). Ignored if --threads is given. At least 1 thread
    /// is always used.
    #[arg(long, default_value_t = 0)]
    reserve: usize,

    /// Verify each GPU crypto primitive against the CPU reference and exit.
    #[arg(long)]
    selftest: bool,

    /// Force the CPU (rayon) search instead of the GPU. The GPU is used by
    /// default when a CUDA device is available.
    #[arg(long)]
    cpu: bool,

    /// Ignore any saved progress and start the search from zero (also wipes the
    /// progress file). Progress is otherwise saved automatically and resumed on
    /// the next run with the same words/address.
    #[arg(long, visible_alias = "new")]
    restart: bool,

    /// Pool mode: a word that MUST appear in every tested 12-word combination.
    /// Repeatable. When more than 12 words are given (a candidate pool), the
    /// tool chooses 12 at a time (always including every --must word) and
    /// searches each choice. Each --must word must also be in the word pool.
    #[arg(long = "must")]
    must: Vec<String>,

    /// Distributed mode: print the job's total block count (and layout) as JSON,
    /// then exit without searching. A coordinator uses this to divide the work.
    #[arg(long)]
    info: bool,

    /// Distributed mode: search only global blocks in the half-open range LO:HI
    /// (e.g. --range 0:500). Used by workers to search a coordinator-assigned
    /// slice. Progress/checkpoint and the FOUND file still work.
    #[arg(long)]
    range: Option<String>,

    /// Remote-node mode: the URL of a coordinator, e.g. http://192.168.1.50:3800.
    /// The binary then becomes a worker node — it repeatedly claims a block range
    /// from the coordinator, searches it, and sends keepalives with progress and
    /// processing rate. Without this flag it runs standalone, exactly as before.
    #[arg(long, visible_alias = "orchestrator")]
    coordinator: Option<String>,

    /// Remote-node mode: this node's name on the coordinator dashboard
    /// (default: the HOSTNAME env var, or node-<pid>).
    #[arg(long)]
    worker_id: Option<String>,

    /// Remote-node mode: seconds between keepalives to the coordinator.
    #[arg(long, default_value_t = 20)]
    keepalive_secs: u64,
}

/// Parses a "LO:HI" range string into (lo, hi), clamped to [0, total].
fn parse_range(s: &str, total: usize) -> anyhow::Result<(usize, usize)> {
    let (a, b) = s
        .split_once(':')
        .with_context(|| format!("--range must be LO:HI, got '{s}'"))?;
    let lo: usize = a.trim().parse().with_context(|| "range LO not a number")?;
    let hi: usize = b.trim().parse().with_context(|| "range HI not a number")?;
    let hi = hi.min(total);
    let lo = lo.min(hi);
    Ok((lo, hi))
}

fn main() -> Result<()> {
    let args = Args::parse();

    if args.selftest {
        #[cfg(feature = "gpu")]
        {
            println!("Running GPU primitive selftests...");
            let ok = gpu::run_selftest()?;
            if ok {
                println!("All selftests passed.");
                return Ok(());
            } else {
                anyhow::bail!("One or more selftests FAILED");
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            anyhow::bail!("--selftest only exists in GPU builds (rebuild with --features gpu)");
        }
    }

    // Remote-node mode: become a worker subordinate to a coordinator.
    if let Some(coord) = args.coordinator.clone() {
        run_remote_node(&args, &coord)?;
        return Ok(());
    }

    let target_address = args
        .target_address
        .as_deref()
        .context("Missing target address")?;

    // 10-12 words: order/fill search. More than 12 (or any --must): pool mode,
    // where 12 are chosen from the candidate pool.
    if args.words.len() < 10 {
        anyhow::bail!(
            "Expected at least 10 words (10-12 to search their order, or more than 12 as a candidate pool), got {}",
            args.words.len()
        );
    }

    let target_address_unchecked = target_address
        .parse::<Address<NetworkUnchecked>>()
        .context("Invalid target Bitcoin address")?;

    let target_address: Address<NetworkChecked> = target_address_unchecked
        .require_network(Network::Bitcoin.into())
        .context("This tool currently only supports mainnet legacy addresses")?;

    let language = parse_language(&args.language)?;
    let start = Instant::now();

    // GPU by default when compiled with the `gpu` feature; otherwise CPU-only.
    #[cfg(feature = "gpu")]
    let found = if args.cpu {
        run_cpu_search(&args, &target_address, language)?
    } else {
        match search_permutations_gpu(&args.words, &target_address, language) {
            Ok(found) => found,
            Err(e) => {
                eprintln!("GPU search unavailable ({e:#}); falling back to CPU.");
                run_cpu_search(&args, &target_address, language)?
            }
        }
    };
    #[cfg(not(feature = "gpu"))]
    let found = {
        let _ = args.cpu; // CPU is the only path in this build
        run_cpu_search(&args, &target_address, language)?
    };
    let elapsed = start.elapsed();

    if !found && !args.info && args.range.is_none() {
        println!(
            "Exhausted all permutations without a match (elapsed: {:?})",
            elapsed
        );
    }

    Ok(())
}

/// Configures the rayon pool and runs the CPU search.
fn run_cpu_search(
    args: &Args,
    target_address: &Address<NetworkChecked>,
    language: Language,
) -> Result<bool> {
    // --info just prints the job layout as JSON and exits; no threads, no noise.
    if !args.info {
        let total_cores = num_cpus::get();
        let num_threads = if args.threads != 0 {
            args.threads.min(total_cores.max(1))
        } else if args.reserve > 0 {
            total_cores.saturating_sub(args.reserve).max(1)
        } else {
            total_cores
        };
        // build_global can only be called once; ignore an already-initialized pool.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build_global();
        println!("Using CPU with {} threads", num_threads);
    }
    if args.info && !(args.words.len() > 12 || !args.must.is_empty()) {
        anyhow::bail!("--info and --range require pool mode (more than 12 words, or at least one --must).");
    }
    if args.words.len() > 12 || !args.must.is_empty() {
        search_pool(
            &args.words,
            &args.must,
            target_address,
            language,
            args.restart,
            args.info,
            args.range.as_deref(),
            None,
        )
    } else {
        search_permutations_parallel(&args.words, target_address, language, args.restart)
    }
}

/// Extracts the 20-byte hash160 from a legacy P2PKH address.
#[cfg(feature = "gpu")]
fn p2pkh_hash160(addr: &Address<NetworkChecked>) -> Result<[u8; 20]> {
    let spk = addr.script_pubkey();
    let bytes = spk.as_bytes();
    // P2PKH scriptPubKey: OP_DUP OP_HASH160 <20> OP_EQUALVERIFY OP_CHECKSIG
    if bytes.len() == 25 && bytes[0] == 0x76 && bytes[1] == 0xa9 && bytes[2] == 0x14 {
        let mut h = [0u8; 20];
        h.copy_from_slice(&bytes[3..23]);
        Ok(h)
    } else {
        anyhow::bail!("Target is not a legacy P2PKH address")
    }
}

/// GPU equivalent of `search_permutations_parallel`. Maps the supplied words to
/// BIP-39 indices, streams candidates to the GPU in batches, and reports a hit.
#[cfg(feature = "gpu")]
fn search_permutations_gpu(
    words: &[String],
    target: &Address<NetworkChecked>,
    language: Language,
) -> Result<bool> {
    let gpu = gpu::Gpu::new()?;
    println!("Using GPU (CUDA)");

    let wordlist: &'static [&'static str] = language.words_by_prefix("");
    let gpu_wordlist = gpu::GpuWordlist::new(wordlist)?;
    let target_h160 = p2pkh_hash160(target)?;

    // Map each supplied word to its BIP-39 index.
    let mut known_idx: Vec<u16> = Vec::with_capacity(words.len());
    for w in words {
        let pos = wordlist
            .iter()
            .position(|x| *x == w)
            .with_context(|| format!("Word '{w}' is not in the {language} BIP-39 wordlist"))?;
        known_idx.push(pos as u16);
    }

    let missing = 12 - words.len();
    if missing > 0 {
        println!(
            "Got {} words; completing {} missing word(s) from the {}-word BIP-39 list.",
            words.len(),
            missing,
            wordlist.len()
        );
    }
    let total = total_candidates(words.len(), wordlist.len(), missing);
    println!(
        "Searching {} candidates on GPU (streamed)...",
        format_number(total)
    );

    let candidates = candidates::stream(known_idx, wordlist.len());
    let batch_size = 1 << 18;
    let hit = gpu.search(candidates, &gpu_wordlist, &target_h160, batch_size)?;

    match hit {
        Some(h) => {
            let phrase: Vec<&str> = h.indices.iter().map(|&i| wordlist[i as usize]).collect();
            let phrase = phrase.join(" ");
            println!("Found matching mnemonic: {}", phrase);
            if missing > 0 {
                let recovered = recovered_words(words, &phrase);
                println!("Recovered missing word(s): {}", recovered.join(" "));
            }
            println!("Candidate index (0-based): {}", h.global_index);
            println!("Derived address: {}", target);
            Ok(true)
        }
        None => Ok(false),
    }
}

pub fn format_number(n: usize) -> String {
    if n >= 1_000_000_000 {
        format!("{:.1}G", n as f64 / 1_000_000_000.0)
    } else if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn parse_language(lang: &str) -> Result<Language> {
    match lang.to_lowercase().as_str() {
        "english" => Ok(Language::English),
        "portuguese" => Ok(Language::Portuguese),
        "spanish" => Ok(Language::Spanish),
        "french" => Ok(Language::French),
        "italian" => Ok(Language::Italian),
        "czech" => Ok(Language::Czech),
        "korean" => Ok(Language::Korean),
        "japanese" => Ok(Language::Japanese),
        "chinese-simplified" => Ok(Language::SimplifiedChinese),
        "chinese-traditional" => Ok(Language::TraditionalChinese),
        _ => anyhow::bail!("Unknown language: {}. Supported: english, portuguese, spanish, french, italian, czech, korean, japanese, chinese-simplified, chinese-traditional", lang),
    }
}

/// How many leading permutation positions define a resumable "block". The search
/// space is partitioned into n!/(n-PREFIX)! disjoint blocks (one per ordered
/// choice of the first PREFIX words); a block is checkpointed only once it has
/// been searched in full, so resuming never skips an untested arrangement.
const RESUME_PREFIX: usize = 3;

fn search_permutations_parallel(
    words: &[String],
    target: &Address<NetworkChecked>,
    language: Language,
    restart: bool,
) -> Result<bool> {
    let derivation_path: DerivationPath = "m/44'/0'/0'/0/0".parse()?;
    let target_str = target.to_string();

    // Shared Secp256k1 context (thread-safe, shared by reference across threads).
    let secp = Secp256k1::new();

    // A valid BIP-39 mnemonic needs 12 words. Whatever is missing is completed
    // from the full 2048-word list for the chosen language.
    let missing = 12 - words.len();

    // `words_by_prefix("")` matches every word, so it yields the full wordlist.
    let wordlist: &'static [&'static str] = language.words_by_prefix("");
    let wl_len = wordlist.len() as u16;

    // Map the known words to BIP-39 indices once, up front.
    let mut known: Vec<u16> = Vec::with_capacity(words.len());
    for w in words {
        let pos = wordlist
            .iter()
            .position(|x| *x == w)
            .with_context(|| format!("Word '{w}' is not in the {language} BIP-39 wordlist"))?;
        known.push(pos as u16);
    }
    // Sort the known indices so the block layout (and the saved progress) is
    // independent of the order the user typed the words in.
    known.sort_unstable();
    let n = known.len();

    if missing > 0 {
        println!(
            "Got {} words; completing {} missing word(s) from the {}-word BIP-39 list.",
            words.len(),
            missing,
            wordlist.len()
        );
    }

    let total = total_candidates(words.len(), wordlist.len(), missing);
    println!(
        "Searching {} candidates (checksum-filtered, streamed)...",
        format_number(total)
    );

    // --- Resume / checkpoint setup -----------------------------------------
    let prefix_len = RESUME_PREFIX.min(n);
    let prefixes = permutation_prefixes(n, prefix_len);
    let total_blocks = prefixes.len();
    let fingerprint = search_fingerprint(&known, language, &target_str, missing, prefix_len);
    let progress_path = progress_file_path();

    let done: Vec<bool> = if restart {
        let _ = std::fs::remove_file(&progress_path);
        vec![false; total_blocks]
    } else {
        match load_progress(&progress_path, &fingerprint, total_blocks) {
            Some(d) => {
                let c = d.iter().filter(|&&x| x).count();
                println!(
                    "Resuming at block {}/{} ({:.1}% already done).",
                    c,
                    total_blocks,
                    100.0 * c as f64 / total_blocks as f64
                );
                d
            }
            None => {
                if progress_path.exists() {
                    println!(
                        "Saved progress is for a different search (or unreadable); starting from zero."
                    );
                }
                vec![false; total_blocks]
            }
        }
    };

    if done.iter().all(|&x| x) {
        println!(
            "All {} blocks have already been searched with no match. Use --restart (or --new) to search again.",
            total_blocks
        );
        return Ok(false);
    }

    // Persist the fingerprint up front so even an early crash can be resumed.
    save_progress(&progress_path, &fingerprint, &done);
    let _ = io::stdout().flush();

    let start_done = done.iter().filter(|&&x| x).count();
    let progress = std::sync::Mutex::new(done);
    let blocks_done = AtomicUsize::new(start_done);
    let found = AtomicBool::new(false);
    let found_indices = std::sync::Mutex::new([0u16; 12]);
    let counter = AtomicUsize::new(0);

    // Each block (an ordered choice of the first `prefix_len` words) is fully
    // independent, so blocks run in parallel with no shared producer. A block is
    // marked done — and the progress file rewritten — only after it is searched
    // to completion.
    prefixes.par_iter().enumerate().for_each(|(b, pos)| {
        if found.load(Ordering::Relaxed) {
            return;
        }
        if progress.lock().unwrap()[b] {
            return; // already completed in an earlier run
        }

        let prefix: Vec<u16> = pos.iter().map(|&i| known[i]).collect();
        let rest: Vec<u16> = (0..n)
            .filter(|i| !pos.contains(i))
            .map(|i| known[i])
            .collect();

        let mut local: usize = 0;
        let mut aborted = false;

        for perm in rest.iter().copied().permutations(rest.len()) {
            if found.load(Ordering::Relaxed) {
                aborted = true;
                break;
            }
            let mut base: Vec<u16> = Vec::with_capacity(n);
            base.extend_from_slice(&prefix);
            base.extend_from_slice(&perm);

            fill_missing(&base, missing, wl_len, &mut |cand: &[u16; 12]| {
                if found.load(Ordering::Relaxed) {
                    return;
                }
                local += 1;
                if local & ((1 << 18) - 1) == 0 {
                    let done_cnt = counter.fetch_add(1 << 18, Ordering::Relaxed) + (1 << 18);
                    println!("Checked {} candidates...", format_number(done_cnt));
                    let _ = io::stdout().flush();
                }

                // Cheap BIP-39 checksum filter: packs the 12 indices into the
                // 16-byte entropy + 4-bit checksum they encode, and rejects
                // ~15/16 of candidates with a single SHA-256, before any PBKDF2.
                let (entropy, cks) = pack_indices(cand);
                let h = sha256::Hash::hash(&entropy);
                if (h.as_byte_array()[0] >> 4) != cks {
                    return;
                }

                // Survivor: rebuild the exact mnemonic from entropy (same words)
                // and run the full BIP-39 -> BIP-32 -> address derivation.
                let mnemonic = match Mnemonic::from_entropy_in(language, &entropy) {
                    Ok(m) => m,
                    Err(_) => return,
                };
                let seed = mnemonic.to_seed("");
                let master_xprv = match Xpriv::new_master(Network::Bitcoin, &seed) {
                    Ok(x) => x,
                    Err(_) => return,
                };
                let child_xprv = match master_xprv.derive_priv(&secp, &derivation_path) {
                    Ok(x) => x,
                    Err(_) => return,
                };
                let child_pub = PublicKey::new(child_xprv.private_key.public_key(&secp));
                let addr: Address<NetworkChecked> = Address::p2pkh(&child_pub, Network::Bitcoin);
                if addr.to_string() == target_str {
                    found.store(true, Ordering::SeqCst);
                    *found_indices.lock().unwrap() = *cand;
                }
            });
        }
        counter.fetch_add(local & ((1 << 18) - 1), Ordering::Relaxed);

        // Only a fully searched block is checkpointed.
        if !aborted && !found.load(Ordering::Relaxed) {
            let mut g = progress.lock().unwrap();
            g[b] = true;
            save_progress(&progress_path, &fingerprint, &g);
            let d = blocks_done.fetch_add(1, Ordering::Relaxed) + 1;
            println!(
                "Blocks: {}/{} ({:.1}%)",
                d,
                total_blocks,
                100.0 * d as f64 / total_blocks as f64
            );
            let _ = io::stdout().flush();
        }
    });

    if found.load(Ordering::SeqCst) {
        let cand = *found_indices.lock().unwrap();
        let phrase: Vec<&str> = cand.iter().map(|&i| wordlist[i as usize]).collect();
        let phrase = phrase.join(" ");
        println!("Found matching mnemonic: {}", phrase);
        if missing > 0 {
            let recovered = recovered_words(words, &phrase);
            println!("Recovered missing word(s): {}", recovered.join(" "));
        }
        println!("Derived address: {}", target_str);
        // Persist the result immediately so an unattended run never loses it.
        write_found(&phrase, &target_str);
        // Search is over; the progress file is no longer needed.
        let _ = std::fs::remove_file(&progress_path);
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Pool mode: choose 12 words from a larger candidate pool (always including
/// every `--must` word) and search the order of each choice. Reuses the same
/// checksum filter, derivation and block-based checkpointing; the saved blocks
/// now span (combination, permutation-block) pairs.
/// Live counters a remote-node keepalive thread reads while a search runs.
struct Telemetry {
    candidates: AtomicUsize,
    blocks_done: AtomicUsize,
}

fn search_pool(
    pool_words: &[String],
    must_words: &[String],
    target: &Address<NetworkChecked>,
    language: Language,
    restart: bool,
    info: bool,
    range: Option<&str>,
    tel: Option<&Telemetry>,
) -> Result<bool> {
    let derivation_path: DerivationPath = "m/44'/0'/0'/0/0".parse()?;
    let target_str = target.to_string();
    let secp = Secp256k1::new();
    let wordlist: &'static [&'static str] = language.words_by_prefix("");

    // Distinct pool indices.
    let mut pool: Vec<u16> = Vec::new();
    for w in pool_words {
        let pos = wordlist
            .iter()
            .position(|x| *x == w)
            .with_context(|| format!("Word '{w}' is not in the {language} BIP-39 wordlist"))?
            as u16;
        if !pool.contains(&pos) {
            pool.push(pos);
        }
    }
    // Locked (--must) indices, which must be part of the pool.
    let mut must: Vec<u16> = Vec::new();
    for w in must_words {
        let pos = wordlist
            .iter()
            .position(|x| *x == w)
            .with_context(|| format!("--must word '{w}' is not in the {language} BIP-39 wordlist"))?
            as u16;
        if !pool.contains(&pos) {
            anyhow::bail!("--must word '{w}' is not in the candidate pool");
        }
        if !must.contains(&pos) {
            must.push(pos);
        }
    }

    let m = must.len();
    if m > 12 {
        anyhow::bail!("Too many --must words ({m}); at most 12.");
    }
    let need = 12 - m;
    let free: Vec<u16> = pool.iter().copied().filter(|p| !must.contains(p)).collect();
    let r = free.len();
    if need > r {
        anyhow::bail!(
            "Pool too small: need {} more word(s) beyond --must, but only {} are available.",
            need,
            r
        );
    }

    // One sorted 12-word set per combination; sorting keeps the block layout
    // (and therefore saved progress) stable.
    let mut free_sorted = free.clone();
    free_sorted.sort_unstable();
    let subsets: Vec<[u16; 12]> = free_sorted
        .iter()
        .copied()
        .combinations(need)
        .map(|chosen| {
            let mut twelve: Vec<u16> = must.clone();
            twelve.extend_from_slice(&chosen);
            twelve.sort_unstable();
            let mut a = [0u16; 12];
            a.copy_from_slice(&twelve);
            a
        })
        .collect();
    let num_subsets = subsets.len();

    let prefixes = permutation_prefixes(12, RESUME_PREFIX);
    let blocks_per_subset = prefixes.len();
    let total_global = num_subsets * blocks_per_subset;

    let per_subset: usize = (1..=12).product();
    let total_cands = num_subsets.saturating_mul(per_subset);

    // Distributed: report the job layout as JSON and exit (no search).
    if info {
        println!(
            "{{\"total_blocks\":{},\"num_subsets\":{},\"blocks_per_subset\":{},\"combinations\":{},\"total_candidates\":{}}}",
            total_global, num_subsets, blocks_per_subset, num_subsets, total_cands
        );
        return Ok(false);
    }

    // Distributed: a worker searches only this slice of the global blocks.
    let (range_lo, range_hi) = match range {
        Some(s) => parse_range(s, total_global)?,
        None => (0, total_global),
    };

    println!(
        "Pool search: {} candidate words, {} locked (--must), choosing {} of {} free.",
        pool.len(),
        m,
        need,
        r
    );
    println!(
        "{} combinations x 12! = {} ordered candidates (checksum-filtered).",
        format_number(num_subsets),
        format_number(total_cands)
    );
    if range.is_some() {
        println!("Searching block range {}:{} of {}.", range_lo, range_hi, total_global);
    }

    // --- Resume / checkpoint ----------------------------------------------
    let fingerprint = pool_fingerprint(&pool, &must, language, &target_str);
    let progress_path = progress_file_path();

    let done: Vec<bool> = if restart {
        let _ = std::fs::remove_file(&progress_path);
        vec![false; total_global]
    } else {
        match load_progress(&progress_path, &fingerprint, total_global) {
            Some(d) => {
                let c = d.iter().filter(|&&x| x).count();
                println!(
                    "Resuming at block {}/{} ({:.1}% already done).",
                    c,
                    total_global,
                    100.0 * c as f64 / total_global as f64
                );
                d
            }
            None => {
                if progress_path.exists() {
                    println!("Saved progress is for a different search (or unreadable); starting from zero.");
                }
                vec![false; total_global]
            }
        }
    };
    if (range_lo..range_hi).all(|i| done[i]) {
        println!("All assigned blocks have already been searched with no match.");
        return Ok(false);
    }
    save_progress(&progress_path, &fingerprint, &done);
    let _ = io::stdout().flush();

    let start_done = done.iter().filter(|&&x| x).count();
    let progress = std::sync::Mutex::new(done);
    let blocks_done = AtomicUsize::new(start_done);
    let last_save = std::sync::Mutex::new(std::time::Instant::now());
    let found = AtomicBool::new(false);
    let found_indices = std::sync::Mutex::new([0u16; 12]);
    let counter = AtomicUsize::new(0);

    (range_lo..range_hi).into_par_iter().for_each(|gid| {
        if found.load(Ordering::Relaxed) {
            return;
        }
        if progress.lock().unwrap()[gid] {
            return;
        }

        let subset = &subsets[gid / blocks_per_subset];
        let pos = &prefixes[gid % blocks_per_subset];
        let prefix: Vec<u16> = pos.iter().map(|&i| subset[i]).collect();
        let rest: Vec<u16> = (0..12).filter(|i| !pos.contains(i)).map(|i| subset[i]).collect();

        let mut local: usize = 0;
        let mut aborted = false;

        for perm in rest.iter().copied().permutations(rest.len()) {
            if found.load(Ordering::Relaxed) {
                aborted = true;
                break;
            }
            let mut cand = [0u16; 12];
            cand[..RESUME_PREFIX].copy_from_slice(&prefix);
            cand[RESUME_PREFIX..].copy_from_slice(&perm);

            local += 1;
            if let Some(t) = tel {
                // finer cadence so the coordinator sees a live rate quickly
                if local & ((1 << 14) - 1) == 0 {
                    t.candidates.fetch_add(1 << 14, Ordering::Relaxed);
                }
            }
            if local & ((1 << 18) - 1) == 0 {
                let dc = counter.fetch_add(1 << 18, Ordering::Relaxed) + (1 << 18);
                println!("Checked {} candidates...", format_number(dc));
                let _ = io::stdout().flush();
            }

            let (entropy, cks) = pack_indices(&cand);
            let h = sha256::Hash::hash(&entropy);
            if (h.as_byte_array()[0] >> 4) != cks {
                continue;
            }
            let mnemonic = match Mnemonic::from_entropy_in(language, &entropy) {
                Ok(mn) => mn,
                Err(_) => continue,
            };
            let seed = mnemonic.to_seed("");
            let master_xprv = match Xpriv::new_master(Network::Bitcoin, &seed) {
                Ok(x) => x,
                Err(_) => continue,
            };
            let child_xprv = match master_xprv.derive_priv(&secp, &derivation_path) {
                Ok(x) => x,
                Err(_) => continue,
            };
            let child_pub = PublicKey::new(child_xprv.private_key.public_key(&secp));
            let addr: Address<NetworkChecked> = Address::p2pkh(&child_pub, Network::Bitcoin);
            if addr.to_string() == target_str {
                found.store(true, Ordering::SeqCst);
                *found_indices.lock().unwrap() = cand;
            }
        }
        counter.fetch_add(local & ((1 << 18) - 1), Ordering::Relaxed);
        if let Some(t) = tel {
            t.candidates.fetch_add(local & ((1 << 14) - 1), Ordering::Relaxed);
        }

        if !aborted && !found.load(Ordering::Relaxed) {
            let mut g = progress.lock().unwrap();
            g[gid] = true;
            if let Some(t) = tel {
                t.blocks_done.fetch_add(1, Ordering::Relaxed);
            }
            let d = blocks_done.fetch_add(1, Ordering::Relaxed) + 1;
            let mut ls = last_save.lock().unwrap();
            if ls.elapsed().as_secs_f32() >= 2.0 || d == total_global {
                save_progress(&progress_path, &fingerprint, &g);
                println!(
                    "Blocks: {}/{} ({:.1}%)",
                    d,
                    total_global,
                    100.0 * d as f64 / total_global as f64
                );
                let _ = io::stdout().flush();
                *ls = std::time::Instant::now();
            }
        }
    });

    // Persist the final state once (so an interrupted-then-finished run is exact).
    {
        let g = progress.lock().unwrap();
        save_progress(&progress_path, &fingerprint, &g);
    }

    if found.load(Ordering::SeqCst) {
        let cand = *found_indices.lock().unwrap();
        let phrase: Vec<&str> = cand.iter().map(|&i| wordlist[i as usize]).collect();
        let phrase = phrase.join(" ");
        println!("Found matching mnemonic: {}", phrase);
        println!("Derived address: {}", target_str);
        write_found(&phrase, &target_str);
        let _ = std::fs::remove_file(&progress_path);
        Ok(true)
    } else {
        println!("No matching 12-word combination found in the pool.");
        Ok(false)
    }
}

/// Fingerprint for a pool search: sorted pool + sorted must-words + language +
/// target + derivation. Changing any of them starts a fresh search.
fn pool_fingerprint(pool: &[u16], must: &[u16], language: Language, target: &str) -> [u8; 32] {
    let mut p = pool.to_vec();
    p.sort_unstable();
    let mut m = must.to_vec();
    m.sort_unstable();
    let mut data: Vec<u8> = Vec::new();
    data.extend_from_slice(b"words-breaker-cpu;pool-v1;");
    data.extend_from_slice(format!("{language}").as_bytes());
    data.push(b';');
    data.extend_from_slice(target.as_bytes());
    data.extend_from_slice(b";pool;");
    for &w in &p {
        data.extend_from_slice(&w.to_le_bytes());
    }
    data.extend_from_slice(b";must;");
    for &w in &m {
        data.extend_from_slice(&w.to_le_bytes());
    }
    data.extend_from_slice(b";m/44'/0'/0'/0/0");
    *sha256::Hash::hash(&data).as_byte_array()
}

/// All ordered choices of `p` distinct positions out of `n` — the identity of
/// each resumable block. The order is deterministic (and depends only on `n`
/// and `p`), so saved block indices stay valid across runs.
fn permutation_prefixes(n: usize, p: usize) -> Vec<Vec<usize>> {
    (0..n).permutations(p).collect()
}

/// Writes the found seed to `words-breaker-FOUND.txt` in the working directory,
/// so a long unattended run never loses the result to a closed or scrolled-off
/// console. The file holds the private key material — keep it secret.
fn write_found(phrase: &str, address: &str) {
    let path = std::env::current_dir()
        .unwrap_or_else(|_| std::path::PathBuf::from("."))
        .join("words-breaker-FOUND.txt");
    let body = format!(
        "==== words-breaker: MATCH FOUND ====\n\n\
         mnemonic (12 words): {phrase}\n\
         address:             {address}\n\
         derivation:          m/44'/0'/0'/0/0\n\n\
         KEEP THIS SECRET. Anyone who reads these 12 words controls the funds.\n\
         Import into a wallet, move the balance to your own address, then delete this file.\n"
    );
    match std::fs::write(&path, body) {
        Ok(_) => println!("*** Seed saved to: {} ***", path.display()),
        Err(e) => eprintln!("WARNING: found the seed but could not write the file ({e}). Copy it from the line above NOW."),
    }
    let _ = io::stdout().flush();
}

/// Absolute path of the progress file (in the current working directory).
fn progress_file_path() -> std::path::PathBuf {
    std::env::current_dir()
        .unwrap_or_else(|_| std::path::PathBuf::from("."))
        .join("words-breaker-progress.txt")
}

/// A stable fingerprint of the search (sorted known indices + language + target
/// + layout). Saved progress is only reused when this matches exactly, so
/// changing the words or address automatically starts a fresh search.
fn search_fingerprint(
    known_sorted: &[u16],
    language: Language,
    target: &str,
    missing: usize,
    prefix_len: usize,
) -> [u8; 32] {
    let mut data: Vec<u8> = Vec::new();
    data.extend_from_slice(b"words-breaker-cpu;v1;");
    data.extend_from_slice(format!("{language}").as_bytes());
    data.push(b';');
    data.extend_from_slice(target.as_bytes());
    data.push(b';');
    data.extend_from_slice(&(missing as u32).to_le_bytes());
    data.extend_from_slice(&(prefix_len as u32).to_le_bytes());
    data.push(b';');
    for &w in known_sorted {
        data.extend_from_slice(&w.to_le_bytes());
    }
    data.extend_from_slice(b";m/44'/0'/0'/0/0");
    *sha256::Hash::hash(&data).as_byte_array()
}

/// Writes the progress file atomically-enough: a partial write from a crash just
/// fails to parse on the next run and is treated as "no progress" (safe).
fn save_progress(path: &std::path::Path, fingerprint: &[u8; 32], done: &[bool]) {
    let total = done.len();
    let mut bits = vec![0u8; (total + 7) / 8];
    for (i, &d) in done.iter().enumerate() {
        if d {
            bits[i / 8] |= 1 << (i % 8);
        }
    }
    let body = format!(
        "words-breaker-progress v1\n{}\n{}\n{}\n",
        hex::encode(fingerprint),
        total,
        hex::encode(&bits)
    );
    let _ = std::fs::write(path, body);
}

/// Loads the completed-block bitset, but only if the file is well-formed and its
/// fingerprint and block count match the current search; otherwise `None`.
fn load_progress(
    path: &std::path::Path,
    fingerprint: &[u8; 32],
    total_blocks: usize,
) -> Option<Vec<bool>> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut lines = text.lines();
    if lines.next()? != "words-breaker-progress v1" {
        return None;
    }
    if lines.next()? != hex::encode(fingerprint) {
        return None;
    }
    if lines.next()?.trim().parse::<usize>().ok()? != total_blocks {
        return None;
    }
    let bits = hex::decode(lines.next()?.trim()).ok()?;
    let mut done = vec![false; total_blocks];
    for (i, slot) in done.iter_mut().enumerate() {
        if (bits.get(i / 8).copied().unwrap_or(0) >> (i % 8)) & 1 == 1 {
            *slot = true;
        }
    }
    Some(done)
}

/// Packs 12 BIP-39 word indices (11 bits each, 132 bits total) into the 16-byte
/// entropy and the 4-bit checksum nibble they encode.
#[inline]
fn pack_indices(idx: &[u16; 12]) -> ([u8; 16], u8) {
    let mut out = [0u8; 16];
    let mut acc: u32 = 0;
    let mut nbits: u32 = 0;
    let mut oi = 0usize;
    for &w in idx {
        acc = (acc << 11) | (w as u32 & 0x7ff);
        nbits += 11;
        while nbits >= 8 {
            nbits -= 8;
            out[oi] = (acc >> nbits) as u8;
            oi += 1;
        }
    }
    let checksum = (acc & 0x0f) as u8; // the final 4 bits
    (out, checksum)
}

/// Invokes `f` on every 12-index candidate formed by inserting `missing` words
/// (each from `0..wl_len`) into every gap of `base`. `missing` is 0, 1, or 2, so
/// the recursion is shallow; the `missing == 0` path allocates nothing.
fn fill_missing(base: &[u16], missing: usize, wl_len: u16, f: &mut impl FnMut(&[u16; 12])) {
    if missing == 0 {
        let mut a = [0u16; 12];
        a.copy_from_slice(base);
        f(&a);
        return;
    }
    let len = base.len();
    let mut next = Vec::with_capacity(len + 1);
    for pos in 0..=len {
        for w in 0..wl_len {
            next.clear();
            next.extend_from_slice(&base[..pos]);
            next.push(w);
            next.extend_from_slice(&base[pos..]);
            fill_missing(&next, missing - 1, wl_len, f);
        }
    }
}

/// Number of candidate phrases for `n` known words with `missing` slots filled
/// from a wordlist of `wordlist_len` words: n! * wordlist_len^missing.
fn total_candidates(n: usize, wordlist_len: usize, missing: usize) -> usize {
    let factorial: usize = (1..=n).product::<usize>().max(1);
    factorial * wordlist_len.pow(missing as u32)
}

/// Returns the words in `phrase` that were not part of the originally supplied
/// `known` words (i.e. the words recovered from the wordlist), as a multiset
/// difference.
fn recovered_words(known: &[String], phrase: &str) -> Vec<String> {
    let mut remaining: Vec<String> = known.to_vec();
    let mut recovered = Vec::new();
    for word in phrase.split_whitespace() {
        if let Some(pos) = remaining.iter().position(|k| k == word) {
            remaining.remove(pos);
        } else {
            recovered.push(word.to_string());
        }
    }
    recovered
}

// ---------------------------------------------------------------------------
// Remote-node (orchestrator worker) mode
// ---------------------------------------------------------------------------

fn worker_id(args: &Args) -> String {
    args.worker_id
        .clone()
        .or_else(|| std::env::var("HOSTNAME").ok())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("node-{}", std::process::id()))
}

/// POST a JSON body to `url`, returning the parsed JSON response (or {} on a
/// non-JSON body). Network errors propagate so the caller can retry.
fn http_post_json(url: &str, body: serde_json::Value) -> anyhow::Result<serde_json::Value> {
    let resp = ureq::post(url)
        .set("Content-Type", "application/json")
        .timeout(Duration::from_secs(30))
        .send_string(&body.to_string())
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let text = resp.into_string()?;
    Ok(serde_json::from_str(&text).unwrap_or_else(|_| serde_json::json!({})))
}

fn json_str_array(v: &serde_json::Value) -> Vec<String> {
    v.as_array()
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default()
}

/// Run as a worker node subordinate to a coordinator: loop claiming block ranges,
/// searching them, and sending keepalives with progress and processing rate.
fn run_remote_node(args: &Args, coord: &str) -> Result<bool> {
    let coord = coord.trim_end_matches('/').to_string();
    let wid = worker_id(args);
    let ka = args.keepalive_secs.max(2);
    println!("Remote node '{}' -> {}", wid, coord);

    // Configure the rayon pool once (threads / reserve), like standalone mode.
    let total_cores = num_cpus::get();
    let n_threads = if args.threads != 0 {
        args.threads.min(total_cores.max(1))
    } else if args.reserve > 0 {
        total_cores.saturating_sub(args.reserve).max(1)
    } else {
        total_cores
    };
    let _ = rayon::ThreadPoolBuilder::new().num_threads(n_threads).build_global();

    let found_path = progress_file_path().with_file_name("words-breaker-FOUND.txt");

    loop {
        let claim = match http_post_json(
            &format!("{coord}/api/claim"),
            serde_json::json!({ "worker": wid.as_str() }),
        ) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("claim failed ({e}); retrying in {ka}s");
                std::thread::sleep(Duration::from_secs(ka));
                continue;
            }
        };

        if claim.get("solved").and_then(|x| x.as_bool()).unwrap_or(false) {
            println!("Coordinator reports the seed was found by another node. Stopping.");
            return Ok(true);
        }
        let idle = claim.get("no_job").and_then(|x| x.as_bool()).unwrap_or(false)
            || claim.get("done").and_then(|x| x.as_bool()).unwrap_or(false);
        if idle {
            // Keep reporting that we are alive and waiting for work.
            let _ = http_post_json(
                &format!("{coord}/api/keepalive"),
                serde_json::json!({ "worker": wid.as_str(), "state": "idle" }),
            );
            std::thread::sleep(Duration::from_secs(ka));
            continue;
        }

        let address = claim.get("address").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let pool = json_str_array(&claim["pool"]);
        let must = json_str_array(&claim["must"]);
        let lo = claim.get("lo").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let hi = claim.get("hi").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
        let job_id = claim.get("job_id").and_then(|x| x.as_str()).unwrap_or("").to_string();

        let addr = match address.parse::<Address<NetworkUnchecked>>() {
            Ok(a) => match a.require_network(Network::Bitcoin) {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("coordinator address not mainnet ({e}); waiting");
                    std::thread::sleep(Duration::from_secs(ka));
                    continue;
                }
            },
            Err(e) => {
                eprintln!("bad address from coordinator ({e}); waiting");
                std::thread::sleep(Duration::from_secs(ka));
                continue;
            }
        };

        let _ = std::fs::remove_file(&found_path); // clear any stale result
        println!("claimed blocks {lo}:{hi}");

        let tel = Telemetry {
            candidates: AtomicUsize::new(0),
            blocks_done: AtomicUsize::new(0),
        };
        let range_blocks = hi.saturating_sub(lo);
        let range_str = format!("{lo}:{hi}");
        let mut search_ok = true;
        let stop = AtomicBool::new(false);

        std::thread::scope(|s| {
            s.spawn(|| {
                let start = Instant::now();
                loop {
                    // wake up to check `stop` twice a second, send a keepalive every `ka` seconds
                    for _ in 0..(ka * 2) {
                        if stop.load(Ordering::Relaxed) {
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(500));
                    }
                    let c = tel.candidates.load(Ordering::Relaxed);
                    let secs = start.elapsed().as_secs_f64().max(0.001);
                    let rate = (c as f64 / secs) as u64;
                    let bd = tel.blocks_done.load(Ordering::Relaxed);
                    let _ = http_post_json(
                        &format!("{coord}/api/keepalive"),
                        serde_json::json!({
                            "worker": wid.as_str(), "state": "working",
                            "lo": lo, "hi": hi, "blocks_done": bd,
                            "range_blocks": range_blocks, "rate": rate, "candidates": c,
                        }),
                    );
                }
            });

            if let Err(e) = search_pool(
                &pool, &must, &addr, Language::English, false, false, Some(&range_str), Some(&tel),
            ) {
                eprintln!("search failed on range {range_str}: {e}");
                search_ok = false;
            }
            stop.store(true, Ordering::Relaxed);
        });

        if !search_ok {
            // Don't mark the chunk done; the coordinator's lease will reassign it.
            std::thread::sleep(Duration::from_secs(ka));
            continue;
        }

        let found = found_path.exists();
        let _ = http_post_json(
            &format!("{coord}/api/report"),
            serde_json::json!({
                "worker": wid.as_str(), "job_id": job_id,
                "lo": lo, "hi": hi, "found": found,
            }),
        );
        if found {
            println!(
                "THIS NODE FOUND THE SEED (saved locally in {}):",
                found_path.display()
            );
            if let Ok(t) = std::fs::read_to_string(&found_path) {
                println!("{t}");
            }
            return Ok(true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Full permutations (length n) produced block-by-block, skipping `done` blocks.
    fn blocked_perms(known: &[u16], p: usize, done: &[bool]) -> Vec<Vec<u16>> {
        let n = known.len();
        let prefixes = permutation_prefixes(n, p);
        let mut out = Vec::new();
        for (b, pos) in prefixes.iter().enumerate() {
            if done.get(b).copied().unwrap_or(false) {
                continue;
            }
            let prefix: Vec<u16> = pos.iter().map(|&i| known[i]).collect();
            let rest: Vec<u16> = (0..n).filter(|i| !pos.contains(i)).map(|i| known[i]).collect();
            for perm in rest.iter().copied().permutations(rest.len()) {
                let mut full = prefix.clone();
                full.extend_from_slice(&perm);
                out.push(full);
            }
        }
        out
    }

    fn naive_perms(known: &[u16]) -> Vec<Vec<u16>> {
        known.iter().copied().permutations(known.len()).collect()
    }

    #[test]
    fn blocks_partition_whole_space() {
        let known = [0u16, 1, 2, 3, 4];
        let p = 3;
        let total = permutation_prefixes(known.len(), p).len();
        let mut a = blocked_perms(&known, p, &vec![false; total]);
        let mut b = naive_perms(&known);
        a.sort();
        b.sort();
        assert_eq!(a, b, "block enumeration must cover the full space exactly");
        assert_eq!(a.len(), 120, "5! permutations");
    }

    #[test]
    fn resume_never_drops_a_candidate() {
        let known = [0u16, 1, 2, 3, 4];
        let p = 3;
        let total = permutation_prefixes(known.len(), p).len();
        let mut done = vec![false; total];
        for i in (0..total).step_by(3) {
            done[i] = true;
        }
        let pending: HashSet<Vec<u16>> = blocked_perms(&known, p, &done).into_iter().collect();
        let done_only: Vec<bool> = done.iter().map(|&x| !x).collect();
        let completed: HashSet<Vec<u16>> = blocked_perms(&known, p, &done_only).into_iter().collect();
        assert!(pending.is_disjoint(&completed), "a block belongs to exactly one side");
        let full: HashSet<Vec<u16>> = naive_perms(&known).into_iter().collect();
        let union: HashSet<Vec<u16>> = pending.union(&completed).cloned().collect();
        assert_eq!(union, full, "done + pending must reconstruct the whole space");
    }

    #[test]
    fn fill_missing_is_complete() {
        let base: Vec<u16> = (0..12).collect();
        let mut got = Vec::new();
        fill_missing(&base, 0, 2048, &mut |c| got.push(*c));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].to_vec(), base);

        let base11: Vec<u16> = (0..11).collect();
        let mut count = 0usize;
        fill_missing(&base11, 1, 3, &mut |c| {
            assert_eq!(c.len(), 12);
            count += 1;
        });
        assert_eq!(count, (11 + 1) * 3, "1 missing word: gaps * wordlist_len");
    }

    #[test]
    fn checksum_filter_accepts_valid_mnemonic() {
        let phrase = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about";
        let m = Mnemonic::parse_in_normalized(Language::English, phrase).unwrap();
        let wl = Language::English.words_by_prefix("");
        let idx: Vec<u16> = phrase
            .split_whitespace()
            .map(|w| wl.iter().position(|x| *x == w).unwrap() as u16)
            .collect();
        let arr: [u16; 12] = idx.try_into().unwrap();
        let (entropy, cks) = pack_indices(&arr);
        let h = sha256::Hash::hash(&entropy);
        assert_eq!(
            h.as_byte_array()[0] >> 4,
            cks,
            "a valid mnemonic must survive the cheap checksum filter"
        );
        let rebuilt = Mnemonic::from_entropy_in(Language::English, &entropy).unwrap();
        assert_eq!(rebuilt.to_string(), m.to_string());
    }

    #[test]
    fn progress_file_roundtrip_and_guards() {
        let fp = [7u8; 32];
        let mut done = vec![false; 20];
        done[0] = true;
        done[5] = true;
        done[19] = true;
        let path = std::env::temp_dir().join(format!("wb-progress-{}.txt", std::process::id()));
        save_progress(&path, &fp, &done);
        assert_eq!(load_progress(&path, &fp, 20).unwrap(), done);
        assert!(load_progress(&path, &[8u8; 32], 20).is_none(), "wrong fingerprint rejected");
        assert!(load_progress(&path, &fp, 21).is_none(), "wrong block count rejected");
        let _ = std::fs::remove_file(&path);
    }
}
