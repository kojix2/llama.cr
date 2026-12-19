require "./spec_helper"
require "../src/llama"

describe Llama::Sampler::Base do
  it "supports close and reports its state" do
    sampler = Llama::Sampler::TopK.new(40)
    sampler.close
    sampler.close

    sampler.closed?.should be_true
    expect_raises(Llama::ClosedError, "Llama::Sampler::TopK is closed") { sampler.unsafe_handle! }
  end

  it "can create and free a sampler" do
    sampler = Llama::Sampler::TopK.new(40)
    sampler.free
    sampler.free

    sampler.to_unsafe.null?.should be_true
  end

  it "raises NotImplementedError when clone is called" do
    sampler = Llama::Sampler::TopK.new(40)
    expect_raises(NotImplementedError, "clone is not supported for Llama::Sampler::TopK") do
      sampler.clone
    end
  end

  it "raises NotImplementedError when dup is called" do
    sampler = Llama::Sampler::TopK.new(40)
    expect_raises(NotImplementedError, "dup is not supported for Llama::Sampler::TopK") do
      sampler.dup
    end
  end

  it "can create advanced samplers" do
    # Test creation of the new sampler types

    # Extended Temperature sampler
    temp_ext = Llama::Sampler::TempExt.new(0.8_f32, 0.5_f32, 1.0_f32)
    temp_ext.should_not be_nil

    # Top-N Sigma sampler
    top_n_sigma = Llama::Sampler::TopNSigma.new(2.0_f32)
    top_n_sigma.should_not be_nil

    # XTC sampler
    xtc = Llama::Sampler::Xtc.new(0.3_f32, 0.8_f32, 1)
    xtc.should_not be_nil

    model = Llama::Model.new(MODEL_PATH)
    vocab = model.vocab

    # Penalties sampler
    penalties = Llama::Sampler::Penalties.new(vocab, 64, 1.1_f32, 0.0_f32, 0.0_f32)
    penalties.should_not be_nil

    # Infill sampler
    infill = Llama::Sampler::Infill.new(vocab)
    infill.should_not be_nil

    # Grammar Lazy Patterns sampler
    grammar = <<-GRAMMAR
      root ::= "test"
      GRAMMAR
    trigger_patterns = ["JSON:"]
    grammar_lazy = Llama::Sampler::GrammarLazyPatterns.new(
      vocab, grammar, "root", trigger_patterns
    )
    grammar_lazy.should_not be_nil
  end
end

describe Llama::SamplerChain do
  it "checks the model lifetime before using a vocabulary-dependent sampler" do
    model = Llama::Model.new(MODEL_PATH)
    vocab = model.vocab
    chain = Llama::SamplerChain.new
    chain.add(Llama::Sampler::Grammar.new(vocab, %(root ::= "ok"), "root"))
    chain.add(Llama::Sampler::GrammarLazyPatterns.new(vocab, %(root ::= "ok"), "root"))
    chain.add(Llama::Sampler::Infill.new(vocab))

    model.close
    expect_raises(Llama::ClosedError) { chain.reset }
    expect_raises(Llama::ClosedError) { chain.accept(0) }
    expect_raises(Llama::ClosedError) { Llama::Sampler::Infill.new(vocab) }
  ensure
    chain.try(&.close)
    model.try(&.close)
  end

  it "supports close and rejects later operations" do
    chain = Llama::SamplerChain.new
    chain.close
    chain.close

    chain.closed?.should be_true
    expect_raises(Llama::ClosedError, "Llama::SamplerChain is closed") { chain.reset }
  end

  it "can create a sampler chain" do
    # Test creation of a sampler chain
    chain = Llama::SamplerChain.new
    chain.should_not be_nil
  end

  it "raises NotImplementedError when clone is called" do
    chain = Llama::SamplerChain.new
    expect_raises(NotImplementedError, "clone is not supported for Llama::SamplerChain") do
      chain.clone
    end
  end

  it "raises NotImplementedError when dup is called" do
    chain = Llama::SamplerChain.new
    expect_raises(NotImplementedError, "dup is not supported for Llama::SamplerChain") do
      chain.dup
    end
  end

  it "can add samplers to the chain" do
    # Test adding various samplers to the chain
    chain = Llama::SamplerChain.new
    k = Llama::Sampler::TopK.new(40)
    p = Llama::Sampler::TopP.new(0.95, 1)
    t = Llama::Sampler::Temp.new(0.8)
    d = Llama::Sampler::Dist.new
    chain.add(k)
    chain.add(p)
    chain.add(t)
    chain.add(d)
    # If we get here without errors, the test passes
  end

  it "rejects adding a sampler already owned by a chain" do
    chain = Llama::SamplerChain.new
    chain2 = Llama::SamplerChain.new
    sampler = Llama::Sampler::TopK.new(40)

    chain.add(sampler)

    expect_raises(Llama::Error, "Sampler is already owned by a sampler chain") do
      chain2.add(sampler)
    end
  end

  it "clears sampler handles after finalizing the chain" do
    chain = Llama::SamplerChain.new
    sampler = Llama::Sampler::TopK.new(40)

    chain.add(sampler)
    chain.finalize

    sampler.to_unsafe.null?.should be_true
  end

  it "frees the chain when the block in .open returns" do
    sampler = Llama::Sampler::TopK.new(40)

    result = Llama::SamplerChain.open do |chain|
      chain.add(sampler)
      chain.to_unsafe.null?.should be_false
      "ok"
    end

    result.should eq("ok")
    # The chain is freed after the block, so the sampler handle is cleared
    sampler.to_unsafe.null?.should be_true
  end

  it "frees the chain in .open even when the block raises" do
    sampler = Llama::Sampler::TopK.new(40)

    expect_raises(Exception, "boom") do
      Llama::SamplerChain.open do |chain|
        chain.add(sampler)
        raise "boom"
      end
    end

    sampler.to_unsafe.null?.should be_true
  end

  it "can remove samplers from the chain and restore ownership" do
    chain = Llama::SamplerChain.new
    k = Llama::Sampler::TopK.new(40)
    p = Llama::Sampler::TopP.new(0.95, 1)
    t = Llama::Sampler::Temp.new(0.8)
    d = Llama::Sampler::Dist.new
    chain.add(k)
    chain.add(p)
    chain.add(t)
    chain.add(d)
    # Remove the second sampler (TopP)
    removed = chain.remove(1)
    removed.should be(p)
    # Ownership should be restored, so it can be added to another chain
    chain2 = Llama::SamplerChain.new
    chain2.add(removed)
    # Remove again from the new chain
    removed2 = chain2.remove(0)
    removed2.should be(removed)
    # If we get here without errors, the test passes
  end

  it "can sample tokens" do
    # Test sampling tokens from a context using the sampler chain

    model = Llama::Model.new(MODEL_PATH)
    context = model.context

    chain = Llama::SamplerChain.new
    chain.add(Llama::Sampler::TopK.new(40))
    chain.add(Llama::Sampler::TopP.new(0.95, 1))
    chain.add(Llama::Sampler::Temp.new(0.8))
    chain.add(Llama::Sampler::Dist.new)

    # Process a simple prompt
    prompt = "Hello"
    input_tokens = model.vocab.tokenize(prompt)

    # Create a batch with the input tokens
    batch = Llama::Batch.from_tokens(input_tokens, true)

    # Process the batch
    context.decode(batch)

    # Sample a token
    token = chain.sample(context)
    token.should be_a(Int32)

    # llama_sampler_sample accepts the token internally. Calling #accept here
    # would advance stateful sampler stages a second time.
  end

  it "advances a stateful grammar exactly once per generated token" do
    Llama::Model.open(MODEL_PATH) do |model|
      model.context do |context|
        Llama::SamplerChain.open do |chain|
          chain.add(Llama::Sampler::Grammar.new(model.vocab, %(root ::= "abc"), "root"))
          chain.add(Llama::Sampler::Greedy.new)

          context.generate_with_sampler("Story:", chain, 8).should eq("abc")
        end
      end
    end
  end
end
