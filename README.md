# Words Breaker — Umbrel app

A self-hosted web panel that recovers a **BIP-39 seed phrase** which derives to a
known legacy Bitcoin address (derivation path `m/44'/0'/0'/0/0`).

Give it a **target address** and a **pool of candidate words**. It picks 12 of
them and searches the **order** of each choice, filtered by the BIP-39 checksum,
across all CPU cores. Built for word-order ("scrambled seed") puzzles and for
recovering your own wallet when you know the words but not their order.

> **It only reveals the seed. It never touches a wallet or moves funds.**
> The found seed is private-key material — keep this app on your local network.

![panel](app/index.html)

## Features

- Web UI: set the target address, the candidate pool, and locked words.
- **Pool mode**: give more than 12 candidates; it tries every way to choose 12
  (always including your locked `--must` words) and search their order.
- **Checksum pre-filter**: ~15/16 of candidates are rejected with one SHA-256
  before the expensive PBKDF2 step.
- **Thread control**: use all cores, or leave some free for other work.
- **Automatic checkpointing**: progress is saved continuously and a run resumes
  exactly where it left off, with block-level progress (`Blocks: 2250/10560`).
- On success the seed is shown in the panel **and** written to
  `words-breaker-FOUND.txt` in the app's data folder.

## Repository layout

A single git repo acts as both the image build context and the Umbrel community
app store (Umbrel only reads `umbrel-app-store.yml` and the `words-breaker/`
folder; it ignores the rest).

```
.
├── umbrel-app-store.yml             # Umbrel community store manifest (repo root)
├── words-breaker/                   # the Umbrel app folder
│   ├── umbrel-app.yml
│   └── docker-compose.yml
├── Dockerfile                       # builds the image (Rust binary + python panel)
├── app/
│   ├── server.py                    # the web panel backend (python stdlib only)
│   └── index.html                   # the web UI
├── src-rust/                        # the Rust search engine (compiled into the image)
│   ├── Cargo.toml / Cargo.lock / build.rs
│   └── src/main.rs
└── README.md
```

## Try it locally (no Docker, no Umbrel)

The panel is pure Python stdlib, so you only need the compiled binary:

```bash
# 1. build the search engine
cd src-rust
cargo build --release          # needs Rust + a C compiler (gcc)

# 2. run the panel
cd ../app
WORDS_BREAKER_BIN=../src-rust/target/release/words-breaker \
WORDS_BREAKER_WORKDIR=./data \
python3 server.py
# open http://localhost:3737
```

## Build and publish the Docker image

Umbrel pulls a prebuilt image, so build it and push it to a registry you own
(Docker Hub, GitHub Container Registry, …):

```bash
# from the repo root
docker build -t ghcr.io/YOUR_GITHUB_USERNAME/words-breaker:1.0.0 .
docker push ghcr.io/YOUR_GITHUB_USERNAME/words-breaker:1.0.0
```

Then edit `words-breaker/docker-compose.yml` and set the `image:` field to the
name you just pushed. Make the pushed package **public** on GitHub so Umbrel can
pull it without credentials.

Test the image before publishing:

```bash
docker run --rm -p 3737:3737 -v "$PWD/data:/data" \
  ghcr.io/YOUR_GITHUB_USERNAME/words-breaker:1.0.0
# open http://localhost:3737
```

## Install on Umbrel

Umbrel installs community apps from a public git repository ("community app
store"). This repo already has `umbrel-app-store.yml` and a `words-breaker/`
folder at its root, so the repo itself is the store.

1. In umbrelOS: **App Store → ⋯ (top right) → Community App Stores → Add**, and
   paste this repo's URL.
2. Open your store and install **Words Breaker**.

Fill in the placeholders first: replace `YOUR_GITHUB_USERNAME` / `YOUR_NAME` in
`umbrel-app.yml` and `docker-compose.yml` with your own values.

## Using the panel

1. **Target Bitcoin address** — the address the seed must derive to.
2. **Candidate words (pool)** — all the words you suspect, space/comma separated
   (more than 12 is fine).
3. **Locked words (`--must`)** — the ones you are confident about; they are in
   every combination tried. Each must also be in the pool. Locking more words
   means far fewer combinations and a much faster search.
4. **Threads** — `0` uses all cores; set a lower number to leave some free.
5. **Start** — watch block-level progress. **Stop** anytime; it resumes later.

Cost rule of thumb: each combination is `12!` = ~479 million orderings. The
number of combinations is `C(free pool, open slots)`, where open slots =
`12 − (number of locked words)`. Lock as many words as you safely can.

## Security

- The found seed controls the funds. Import it into a wallet, move the balance
  quickly (with a high fee) to an address **you** own, then delete
  `words-breaker-FOUND.txt`.
- Keep this panel on your local network. On Umbrel it sits behind Umbrel's
  authentication; do not expose port 3737 to the internet.
- Nothing is sent anywhere — all computation is local.

## Credits & license

The search engine is based on the open-source project
[`lmajowka/words-breaker-gpu`](https://github.com/lmajowka/words-breaker-gpu),
with a CPU-only build, pool/`--must` selection, automatic checkpointing, a
found-seed file, and this web panel added. Please credit the original author and
comply with the original repository's license when publishing.
