require "./spec_helper"

# This file contains tests that require an actual model file
# Run with: crystal spec spec/model_spec.cr -- --model=/path/to/model.gguf

describe "Llama with model" do
  it "rejects close while child creation is reserved" do
    model = Llama::Model.new(MODEL_PATH)
    lease = model.begin_child_creation!
    expect_raises(Llama::BusyError, "Llama::Model is busy") { model.close }
    model.cancel_child_creation!(lease)
    expect_raises(Llama::Error, "invalid model child-creation lease") do
      model.cancel_child_creation!(lease)
    end
    model.close
  end

  it "closes owned contexts before closing the model" do
    model = Llama::Model.new(MODEL_PATH)
    context = model.context

    model.close

    model.closed?.should be_true
    context.closed?.should be_true
    expect_raises(Llama::ClosedError, "Llama::Model is closed") { model.n_params }
    expect_raises(Llama::ClosedError, "Llama::Context is closed") { context.n_ctx }
  end

  it "maintains the closing state when another close is rejected" do
    model = Llama::Model.new(MODEL_PATH)
    context = model.context
    observed = false
    Llama.log_set do |_level, message|
      next if observed || !message.starts_with?("~llama_context:")
      observed = true
      expect_raises(Llama::BusyError) { model.close }
      expect_raises(Llama::ClosedError) { model.begin_operation! }
    end

    model.close
    observed.should be_true
    Llama.take_log_callback_error.should be_nil
    context.closed?.should be_true
    model.closed?.should be_true
  ensure
    Llama.log_level = Llama::LOG_LEVEL_ERROR
    model.try(&.close)
  end

  it "loads the model" do
    model = Llama::Model.new(MODEL_PATH)
    model.should_not be_nil
    model.n_params.should be > 0
    model.n_layer_nextn.should be >= 0
    model.ftype.should be_a(Llama::LibLlama::LlamaFtype)
    puts "  - Model parameters: #{model.n_params}"
    puts "  - Embedding size: #{model.n_embd}"
    puts "  - Layers: #{model.n_layer}"
    puts "  - Attention heads: #{model.n_head}"
  end

  it "queries SWA layers and handles absent metadata arrays through the native API" do
    Llama::Model.open(MODEL_PATH) do |model|
      handle = model.unsafe_handle!
      swa_layers = Llama::LibLlama.llama_model_n_layer_swa(handle)
      swa_layers.should be >= 0
      swa_layers.should be <= model.n_layer
      key = "llama.cr.spec.missing"
      Llama::LibLlama.llama_model_meta_arr_n(handle, key).should eq(-1)
      Llama::LibLlama.llama_model_meta_arr_str(handle, key, 0).null?.should be_true
    end
  end

  it "loads the model with each lazy loading mode" do
    {Llama::LazyMode::AUTO, Llama::LazyMode::OFF, Llama::LazyMode::ON}.each do |lazy_mode|
      model = Llama::Model.new(MODEL_PATH, lazy_mode: lazy_mode)
      model.n_params.should be > 0
      model.free
    end
  end

  it "forwards lazy loading mode through .open" do
    Llama::Model.open(MODEL_PATH, lazy_mode: Llama::LazyMode::OFF) do |model|
      model.n_params.should be > 0
    end
  end

  it "raises NotImplementedError when clone is called" do
    model = Llama::Model.new(MODEL_PATH)
    expect_raises(NotImplementedError, "clone is not supported for Llama::Model") do
      model.clone
    end
  end

  it "frees the model when the block in .open returns" do
    model_refs = [] of Llama::Model

    result = Llama::Model.open(MODEL_PATH) do |model|
      model.n_params.should be > 0
      model_refs << model
      "ok"
    end

    result.should eq("ok")
    model_refs.first.to_unsafe.null?.should be_true
  end

  it "frees the model in .open even when the block raises" do
    model_refs = [] of Llama::Model

    expect_raises(Exception, "boom") do
      Llama::Model.open(MODEL_PATH) do |model|
        model_refs << model
        raise "boom"
      end
    end

    model_refs.first.to_unsafe.null?.should be_true
  end

  it "frees the context when the block in Model#context returns" do
    model = Llama::Model.new(MODEL_PATH)
    context_refs = [] of Llama::Context

    result = model.context(n_ctx: 256_u32) do |context|
      context.n_ctx.should eq(256)
      context_refs << context
      "ok"
    end

    result.should eq("ok")
    context_refs.first.to_unsafe.null?.should be_true
    # The model itself is still alive
    model.to_unsafe.null?.should be_false
    model.free
  end

  it "frees the context when the block in Context#open returns" do
    model = Llama::Model.new(MODEL_PATH)
    context = model.context(n_ctx: 256_u32)
    ctx_ref = context

    context.open do |ctx|
      ctx.n_ctx.should eq(256)
      "ok"
    end

    ctx_ref.to_unsafe.null?.should be_true
    model.free
  end

  it "raises NotImplementedError when dup is called" do
    model = Llama::Model.new(MODEL_PATH)
    expect_raises(NotImplementedError, "dup is not supported for Llama::Model") do
      model.dup
    end
  end

  it "checks model architecture properties" do
    model = Llama::Model.new(MODEL_PATH)

    # Test encoder/decoder properties
    puts "  - Has encoder: #{model.has_encoder?}"
    puts "  - Has decoder: #{model.has_decoder?}"

    # Test if model is recurrent
    puts "  - Is recurrent: #{model.recurrent?}"

    # Test RoPE frequency scaling factor
    puts "  - RoPE frequency scaling factor: #{model.rope_freq_scale_train}"

    # Test decoder start token
    decoder_start_token = model.decoder_start_token
    puts "  - Decoder start token: #{decoder_start_token}"

    # These are informational tests, not assertions
    # We just want to make sure the methods don't crash
    model.has_encoder?.should be_a(Bool)
    model.has_decoder?.should be_a(Bool)
    model.recurrent?.should be_a(Bool)
    model.rope_freq_scale_train.should be_a(Float32)
    model.decoder_start_token.should be_a(Int32)
  end

  it "accesses the vocabulary" do
    model = Llama::Model.new(MODEL_PATH)
    vocab = model.vocab
    vocab.should_not be_nil
    vocab.n_tokens.should be > 0
    puts "  - Vocabulary size: #{vocab.n_tokens}"
  end

  it "tokenizes text" do
    model = Llama::Model.new(MODEL_PATH)
    vocab = model.vocab

    text = "Hello, world!"
    tokens = vocab.tokenize(text)
    tokens.should be_a(Array(Int32))
    tokens.size.should be > 0
    puts "  - Tokenized '#{text}' to #{tokens.size} tokens: #{tokens.inspect}"
  end

  it "creates a context" do
    model = Llama::Model.new(MODEL_PATH)
    context = model.context
    context.should_not be_nil
  end

  it "returns the model size" do
    model = Llama::Model.new(MODEL_PATH)
    size = model.model_size
    size.should be > 0
    puts "  - Model size: #{size} bytes"
  end

  it "accesses model metadata" do
    model = Llama::Model.new(MODEL_PATH)
    metadata = model.metadata
    metadata.should be_a(Hash(String, String))
    metadata_count = model.metadata_count
    metadata_count.should be >= 0
    metadata.size.should eq(metadata_count)
    puts "  - Metadata count: #{metadata_count}"
    puts "  - Metadata keys: #{metadata.keys.inspect}"

    if metadata_count > 0
      # Check first key and value accessors
      key = model.metadata_key_at(0)
      value = model.metadata_value_at(0)
      key.should be_a(String)
      value.should be_a(String)
      # Check value by key
      unless key.nil? || value.nil?
        value_by_key = model.metadata_value(key)
        value_by_key.should eq(value)
      end
      puts "  - First metadata key: #{key}"
      puts "  - First metadata value: #{value}"
    end
  end

  it "generates text" do
    prompt = "Hello, my name is"
    response = Llama.generate(MODEL_PATH, prompt, max_tokens: 10)
    response.should be_a(String)
    response.should_not be_empty
    puts "  - Prompt: '#{prompt}'"
    puts "  - Response: '#{response}'"
  end
end
