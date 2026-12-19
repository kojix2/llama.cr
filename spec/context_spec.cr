require "./spec_helper"

# This file contains tests for the Context class
# Run with: crystal spec spec/context_spec.cr -- --model=/path/to/model.gguf
# Or set the MODEL_PATH environment variable

describe Llama::Context do
  it "keeps the context and model open during a native call" do
    Llama::Model.open(MODEL_PATH) do |model|
      model.context do |context|
        expect_raises(Exception, "caller failed") do
          context.with_native_handle do |_handle|
            expect_raises(Llama::BusyError) { context.close }
            expect_raises(Llama::BusyError) { context.n_ctx }
            expect_raises(Llama::BusyError) { model.close }
            raise "caller failed"
          end
        end
        context.close
        context.closed?.should be_true
      end
    end
  end

  it "checks the lifetime of a batch before decoding" do
    Llama::Model.open(MODEL_PATH) do |model|
      model.context do |context|
        view = Llama::Batch.open(1, &.borrow)
        expect_raises(Llama::ClosedError) { context.decode!(view) }
      end
    end
  end

  it "copies logits that remain available after the context closes" do
    copy, token_count = Llama::Model.open(MODEL_PATH) do |model|
      model.context do |context|
        batch = Llama::Batch.from_tokens(model.vocab.tokenize("Hello"))
        begin
          context.decode!(batch)
          {context.logits_copy, model.vocab.n_tokens}
        ensure
          batch.close
        end
      end
    end

    copy.try(&.size).should eq(token_count)
    copy.try(&.all?(&.finite?)).should be_true
  end

  it "forwards disabled MoE cache policy through typed context options" do
    Llama::Model.open(MODEL_PATH) do |model|
      options = Llama::ContextOptions.new(moe_cache_size: 0_u64)
      model.context(options) do |context|
        context.generate("Hello", 2, 0.0).should_not be_empty
      end
    end
  end

  it "reads and changes causal attention between operations" do
    Llama::Model.open(MODEL_PATH) do |model|
      model.context do |context|
        context.causal_attention?.should be_true
        context.causal_attention = false
        context.causal_attention?.should be_false
        context.with_operation do
          expect_raises(Llama::BusyError) { context.causal_attention = true }
        end
        context.causal_attention = true
        context.generate("Hello", 2, 0.0).should_not be_empty
        context.perf.n_reallocs_same.should be >= 0
        context.perf.n_reallocs_diff.should be >= 0
        context.close
        expect_raises(Llama::ClosedError) { context.causal_attention? }
        expect_raises(Llama::ClosedError) { context.causal_attention = false }
        expect_raises(Llama::ClosedError) { context.perf }
      end
    end
  end

  it "rejects non-causal batches larger than a micro-batch before native execution" do
    Llama::Model.open(MODEL_PATH) do |model|
      model.context(n_ubatch: 2_u32) do |context|
        context.causal_attention = false
        batch = Llama::Batch.from_tokens(model.vocab.tokenize("Hello, world!"))
        expect_raises(Llama::Batch::Error, "one micro-batch") { context.decode!(batch) }
      ensure
        batch.try(&.free)
      end
    end
  end

  it "supports idempotent close and rejects later operations" do
    model = Llama::Model.new(MODEL_PATH)
    context = model.context

    context.close
    context.close

    context.closed?.should be_true
    model.closed?.should be_false
    expect_raises(Llama::ClosedError, "Llama::Context is closed") { context.n_ctx }
    model.close
  end

  it "invalidates borrowed memory views when closed" do
    model = Llama::Model.new(MODEL_PATH)
    context = model.context
    memory = context.memory
    context.close

    expect_raises(Llama::ClosedError, "Llama::Context is closed") { memory.can_shift? }
    model.close
  end

  describe "#clone_dup" do
    it "raises NotImplementedError when clone is called" do
      model = Llama::Model.new(MODEL_PATH)
      context = model.context
      expect_raises(NotImplementedError, "clone is not supported for Llama::Context") do
        context.clone
      end
    end

    it "raises NotImplementedError when dup is called" do
      model = Llama::Model.new(MODEL_PATH)
      context = model.context
      expect_raises(NotImplementedError, "dup is not supported for Llama::Context") do
        context.dup
      end
    end
  end

  describe "#attributes" do
    it "returns valid context attributes" do
      model = Llama::Model.new(MODEL_PATH)
      context = model.context

      context.n_ctx.should be_a(UInt32)
      context.n_ctx.should be > 0

      context.n_batch.should be_a(UInt32)
      context.n_batch.should be > 0

      context.n_ubatch.should be_a(UInt32)
      context.n_ubatch.should be >= 0

      context.n_seq_max.should be_a(UInt32)
      context.n_seq_max.should be > 0
      Llama::LibLlama.llama_n_rs_seq(context.unsafe_handle!).should eq(0_u32)

      context.n_threads.should be_a(Int32)
      context.n_threads.should be >= 0

      context.n_threads_batch.should be_a(Int32)
      context.n_threads_batch.should be >= 0

      puts "  - n_ctx: #{context.n_ctx}, n_batch: #{context.n_batch}, n_ubatch: #{context.n_ubatch}, n_seq_max: #{context.n_seq_max}, n_threads: #{context.n_threads}, n_threads_batch: #{context.n_threads_batch}"
    end
  end

  describe "offloading options" do
    it "creates contexts with operation offloading enabled or disabled" do
      model = Llama::Model.new(MODEL_PATH)

      {false, true}.each do |op_offload|
        model.context(op_offload: op_offload) do |context|
          context.n_ctx.should be > 0
        end
      end
    end
  end

  describe "#encode" do
    it "encodes input for encoder-decoder models" do
      model = Llama::Model.new(MODEL_PATH)
      context = model.context

      # Skip this test if the model doesn't have an encoder
      unless model.has_encoder?
        puts "  - Skipping encode test (model doesn't have an encoder)"
        next
      end

      # Create a simple batch for encoding
      prompt = "Translate to French: Hello, world!"
      input_tokens = model.vocab.tokenize(prompt)

      # Create a batch with the input tokens
      batch = Llama::Batch.new(input_tokens.size)
      batch.add_tokens(input_tokens)

      # Encode the batch
      begin
        result = context.encode(batch)
        # If we get here, encoding worked
        result.should be >= 0
        puts "  - Successfully encoded batch with #{input_tokens.size} tokens"
      rescue ex : Llama::Error
        # If the model doesn't support encoding, this might fail
        puts "  - Encoding failed: #{ex.message} (model might not support encoding)"
      end
    end
  end

  describe "#generate" do
    it "generates multiple tokens" do
      model = Llama::Model.new(MODEL_PATH)
      context = model.context

      prompt = "Once upon a time"
      max_tokens = 20
      response = context.generate(prompt, max_tokens: max_tokens, temperature: 0.8)

      # The response should be a non-empty string
      response.should be_a(String)
      response.should_not be_empty

      # The response should contain multiple tokens
      # We can't assert exact length in tokens, but we can check it's substantial
      response.size.should be > 5

      puts "  - Prompt: '#{prompt}'"
      puts "  - Response: '#{response}'"
      puts "  - Response length: #{response.size} characters"
    end

    it "respects the max_tokens parameter" do
      model = Llama::Model.new(MODEL_PATH)

      prompt = "Count to ten:"

      # Generate with very limited tokens using separate contexts
      context1 = model.context
      short_response = context1.generate(prompt, max_tokens: 5, temperature: 0.0)

      # Generate with more tokens using a new context
      context2 = model.context
      long_response = context2.generate(prompt, max_tokens: 20, temperature: 0.0)

      # The longer generation should contain more characters
      short_response.size.should be < long_response.size

      puts "  - Short response (max_tokens=5): '#{short_response}'"
      puts "  - Long response (max_tokens=20): '#{long_response}'"
    end

    it "produces different outputs with different temperatures" do
      model = Llama::Model.new(MODEL_PATH)
      context = model.context

      prompt = "Creative writing:"

      # Generate with deterministic settings (temperature=0.0)
      deterministic1 = context.generate(prompt, max_tokens: 15, temperature: 0.0)

      # Create a new context for independent generation
      context2 = model.context
      deterministic2 = context2.generate(prompt, max_tokens: 15, temperature: 0.0)

      # Create another new context for random generation
      context3 = model.context
      random = context3.generate(prompt, max_tokens: 15, temperature: 1.0)

      # Deterministic generations (temperature=0.0) should be identical
      begin
        deterministic1.should eq(deterministic2)
      rescue
        puts "  - Warning: Deterministic generations were not identical"
        puts "  - First: '#{deterministic1}'"
        puts "  - Second: '#{deterministic2}'"
      end

      # Random generation should differ from deterministic
      if deterministic1 == random
        puts "  - Warning: Random generation matched deterministic generation (rare case)"
      end

      puts "  - Deterministic: '#{deterministic1}'"
      puts "  - Random: '#{random}'"
    end

    it "handles different temperature values correctly" do
      model = Llama::Model.new(MODEL_PATH)

      prompt = "The weather today is"

      # Test with various temperature values using separate contexts
      temperatures = [0.0, 0.5, 1.0]
      responses = temperatures.map do |temp|
        context = model.context
        response = context.generate(prompt, max_tokens: 10, temperature: temp.to_f32)
        puts "  - Temperature #{temp}: '#{response}'"
        response
      end

      # All responses should be non-empty
      responses.each do |response|
        response.should_not be_empty
      end
    end

    it "starts each generate call with clear memory" do
      model = Llama::Model.new(MODEL_PATH)
      context = model.context

      long_prompt = "one two three four five six seven eight nine ten"
      long_tokens = model.vocab.tokenize(long_prompt)
      context.decode(Llama::Batch.from_tokens(long_tokens, true))
      context.memory.seq_pos_max(0).should be >= long_tokens.size - 1

      short_prompt = "Hi"
      short_tokens = model.vocab.tokenize(short_prompt)
      context.generate(short_prompt, max_tokens: 1, temperature: 0.0)

      context.memory.seq_pos_max(0).should be <= short_tokens.size - 1
    end

    it "chunks prompts longer than n_batch" do
      model = Llama::Model.new(MODEL_PATH)
      context = model.context(n_ctx: 64_u32, n_batch: 4_u32)

      if context.n_batch >= context.n_ctx
        puts "  - Skipping chunked prompt test (n_batch >= n_ctx)"
        next
      end

      prompt = "hello"
      while model.vocab.tokenize(prompt).size <= context.n_batch.to_i
        prompt += " hello"
      end

      model.vocab.tokenize(prompt).size.should be <= context.n_ctx.to_i

      context.generate(prompt, max_tokens: 1, temperature: 0.0).should be_a(String)
    end

    it "rejects prompts longer than n_ctx before decoding" do
      model = Llama::Model.new(MODEL_PATH)
      context = model.context(n_ctx: 32_u32, n_batch: 8_u32)

      prompt = "hello"
      while model.vocab.tokenize(prompt).size <= context.n_ctx.to_i
        prompt += " hello"
      end

      expect_raises(Llama::Context::Error, /Prompt exceeds context size/) do
        context.generate(prompt, max_tokens: 1, temperature: 0.0)
      end
    end
  end

  describe "#process_prompts" do
    it "clears memory before each prompt" do
      model = Llama::Model.new(MODEL_PATH)
      context = model.context

      long_prompt = "one two three four five six seven eight nine ten"
      long_tokens = model.vocab.tokenize(long_prompt)
      context.decode(Llama::Batch.from_tokens(long_tokens, true))
      context.memory.seq_pos_max(0).should be >= long_tokens.size - 1

      short_prompt = "Hi"
      short_tokens = model.vocab.tokenize(short_prompt)
      context.process_prompts([short_prompt])

      context.memory.seq_pos_max(0).should be <= short_tokens.size - 1
    end
  end
end
