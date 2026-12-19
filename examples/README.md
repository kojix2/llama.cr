# llama.cr Examples

Install [Crystal](https://crystal-lang.org/install/) and
[llama.cpp b13368 (v1.2.0)](../README.md#installation). Run the commands below
from `examples/`. To download a small chat model, run `bash download_tinyllama.sh`
and use `models/tinyllama.gguf` as the model path.

## Build and Run

Set the compiler and runtime library paths. Use the directory containing the
llama.cpp libraries, such as the extracted `llama-b13368` release directory.

```sh
export LIBRARY_PATH=/path/to/llama-b13368
export LD_LIBRARY_PATH="$LIBRARY_PATH"   # Linux
export DYLD_LIBRARY_PATH="$LIBRARY_PATH" # macOS
```

### Text Generation and Chat

```sh
crystal build minimal.cr
./minimal --model /path/to/model.gguf --prompt "Once upon a time"

crystal build simple.cr
./simple --model /path/to/model.gguf "Once upon a time"

crystal build chat.cr
./chat --model /path/to/model.gguf

crystal build streaming.cr
./streaming --model /path/to/model.gguf --prompt "Once upon a time"
```

`minimal.cr` uses `Llama.generate`, `simple.cr` shows manual sampler selection,
and `streaming.cr` emits UTF-8 chunks from a `Session`.

### Embeddings and Tokenization

```sh
crystal build embedding.cr
./embedding --model /path/to/embedding-model.gguf "one" "two"

crystal build tokenize.cr
./tokenize --model /path/to/model.gguf --prompt "Hello, world!"
```

### Web Chat Server

Install the dependencies from `examples/shard.yml` and start the server.

```sh
shards install
crystal build server.cr
./server --model /path/to/model.gguf --port 3000
```

Open <http://localhost:3000>. The browser animates each response after the server
returns it. After `shards install`, `shards build` builds all seven examples into
`bin/`.

## Troubleshooting

For linker or loader errors, check that the library directory contains both
llama.cpp and ggml and that the paths above point to it. If backend auto-detection
fails, set `GGML_BACKEND_PATH` to the backend library file for your platform.

```sh
export GGML_BACKEND_PATH="$LIBRARY_PATH/libggml-cpu-x64.so" # Linux x64 archive
```
