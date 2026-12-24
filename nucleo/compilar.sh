#!/bin/sh
# Compila o núcleo no PC (x86_64) para a Orange Pi RV2. A placa não precisa ter Rust.
# Uso: ./compilar.sh [jobs]
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
J=${1:-2}
DEST=../artflow/_lib
ALVO=riscv64gc-unknown-linux-musl   # só fornece core/alloc; o .so final usa a glibc da placa
COMUM="-C target-feature=-crt-static -C linker=rust-lld -C linker-flavor=ld.lld -C link-self-contained=no -C default-linker-libraries=no -C relocation-model=pic -C link-arg=--allow-shlib-undefined -C link-arg=-soname=libartflow.so"
construir() { # nome, alvo, flags, extras
    RUSTFLAGS="$3" nice cargo build --release -j "$J" $4 --target-dir "target/$1" >"target/$1.log" 2>&1 \
        || { cat "target/$1.log"; exit 1; }
    cp "target/$1/$2/libartflow.so" "$DEST/$5"
    echo "ok: $5"
}
mkdir -p target
construir rvv $ALVO/release "$COMUM -C target-cpu=spacemit-x60 --cfg rvv" "--target $ALVO" libartflow-riscv64-rvv.so & A=$!
construir base $ALVO/release "$COMUM" "--target $ALVO" libartflow-riscv64.so & B=$!
construir pc release "-C target-cpu=x86-64-v2" "--features std" libartflow-x86_64.so & C=$!
wait $A; wait $B; wait $C
