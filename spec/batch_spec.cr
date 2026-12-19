require "./support/integration_helper"

describe Llama::Batch do
  it "supports close and rejects use after close" do
    batch = Llama::Batch.from_tokens([1, 2, 3])
    batch.close
    batch.close

    batch.closed?.should be_true
    expect_raises(Llama::ClosedError, "Llama::Batch is closed") { batch.n_tokens }
  end

  describe ".new" do
    it "creates a batch with the specified parameters" do
      batch = Llama::Batch.new(10)
      batch.should_not be_nil
      batch.n_tokens.should eq(10)
    end

    it "raises an error with invalid parameters" do
      expect_raises(ArgumentError) do
        Llama::Batch.new(0)
      end

      expect_raises(ArgumentError) do
        Llama::Batch.new(-5)
      end
    end
  end

  describe "#free" do
    it "can free an owned batch multiple times" do
      batch = Llama::Batch.new(10)

      batch.free
      batch.free
    end
  end

  describe "#clone_dup" do
    it "raises NotImplementedError when clone is called" do
      batch = Llama::Batch.new(10)
      expect_raises(NotImplementedError, "clone is not supported for Llama::Batch") do
        batch.clone
      end
    end

    it "raises NotImplementedError when dup is called" do
      batch = Llama::Batch.new(10)
      expect_raises(NotImplementedError, "dup is not supported for Llama::Batch") do
        batch.dup
      end
    end
  end

  describe ".get_one" do
    it "creates a batch from an array of tokens" do
      tokens = [1, 2, 3, 4, 5]
      batch = Llama::Batch.get_one(tokens)
      batch.should_not be_nil
      batch.n_tokens.should eq(tokens.size)
    end

    it "rejects empty token arrays" do
      tokens = [] of Int32
      expect_raises(ArgumentError, "Tokens array cannot be empty") do
        Llama::Batch.get_one(tokens)
      end
    end
  end

  describe ".from_tokens" do
    it "copies tokens into owned batch storage" do
      tokens = [10, 20, 30]
      batch = Llama::Batch.from_tokens(tokens)
      handle = batch.to_unsafe

      handle.n_tokens.should eq(tokens.size)
      tokens.each_with_index do |token, i|
        handle.token[i].should eq(token)
      end
    end
  end

  describe "#set_token" do
    it "sets a token at the specified index" do
      batch = Llama::Batch.new(5)
      # This test just ensures that set_token doesn't raise an error
      batch.set_token(0, 42)
      batch.set_token(1, 43, 1)
      batch.set_token(2, 44, 2, [1] of Int32)
      batch.set_token(3, 45, 3, [1, 2] of Int32, true)
      batch.set_token(4, 46, 4, [1, 2, 3] of Int32, false)
    end

    it "sets logits to false explicitly" do
      batch = Llama::Batch.new(1)

      batch.set_token(0, 42, logits: true)
      batch.to_unsafe.logits[0].should eq(1_i8)

      batch.set_token(0, 42, logits: false)
      batch.to_unsafe.logits[0].should eq(0_i8)
    end

    it "raises an error with invalid index" do
      batch = Llama::Batch.new(3)
      expect_raises(IndexError) do
        batch.set_token(-1, 42)
      end

      expect_raises(IndexError) do
        batch.set_token(3, 42)
      end
    end

    it "raises an error for embedding batches" do
      batch = Llama::Batch.new(1, 4)

      expect_raises(ArgumentError, "Batch is not token-based") do
        batch.set_token(0, 42)
      end
    end
  end

  describe "#set_embedding" do
    it "uses the allocated dimension for every row" do
      batch = Llama::Batch.new(2, 4)
      first = [1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32]
      last = [5.0_f32, 6.0_f32, 7.0_f32, 8.0_f32]
      batch.set_embedding(0, first)
      batch.set_embedding(1, last)

      4.times do |index|
        batch.to_unsafe.embd[index].should eq(first[index])
        batch.to_unsafe.embd[4 + index].should eq(last[index])
      end
      batch.close
    end

    it "rejects rows that do not exactly match the allocated dimension" do
      batch = Llama::Batch.new(1, 4)
      expect_raises(ArgumentError, /expected 4, got 3/) do
        batch.set_embedding(0, [1.0_f32, 2.0_f32, 3.0_f32])
      end
      expect_raises(ArgumentError, /expected 4, got 5/) do
        batch.set_embedding(0, [1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32, 5.0_f32])
      end
      batch.close
    end

    it "rejects mutation when a borrowed batch has no known dimension" do
      owner = Llama::Batch.new(1, 4)
      borrowed = Llama::Batch.new(owner.to_unsafe)
      expect_raises(ArgumentError, "Embedding dimension is unknown for this borrowed batch") do
        borrowed.set_embedding(0, [1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32])
      end
      borrowed.close
      owner.close
    end

    it "allows a borrowed embedding batch with an explicit dimension" do
      owner = Llama::Batch.new(1, 4)
      borrowed = Llama::Batch.new(owner.to_unsafe, n_seq_max: 8, embedding_dimension: 4)
      borrowed.set_embedding(0, [1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32])
      owner.to_unsafe.embd[3].should eq(4.0_f32)
      borrowed.close
      owner.close
    end

    it "sets logits to false explicitly" do
      batch = Llama::Batch.new(1, 4)

      batch.set_embedding(0, [0.0_f32, 1.0_f32, 2.0_f32, 3.0_f32], logits: true)
      batch.to_unsafe.logits[0].should eq(1_i8)

      batch.set_embedding(0, [0.0_f32, 1.0_f32, 2.0_f32, 3.0_f32], logits: false)
      batch.to_unsafe.logits[0].should eq(0_i8)
    end

    it "raises an error for token batches" do
      batch = Llama::Batch.new(1)

      expect_raises(ArgumentError, "Batch is not embedding-based") do
        batch.set_embedding(0, [0.0_f32])
      end
    end
  end

  it "keeps a borrowed batch within its owner's capacity and lifetime" do
    borrowed = Llama::Batch.open(1, n_seq_max: 1) do |owner|
      view = owner.borrow
      view.set_token(0, 2, seq_ids: [0, 1])
      owner.to_unsafe.n_seq_id[0].should eq(1)
      view.with_native_handle { expect_raises(Llama::BusyError) { owner.close } }
      view
    end

    borrowed.closed?.should be_true
    expect_raises(Llama::ClosedError) { borrowed.n_tokens }
  end

  it "requires sequence capacity before mutating externally supplied storage" do
    Llama::Batch.open(1) do |owner|
      view = Llama::Batch.new(owner.to_unsafe)
      expect_raises(ArgumentError, "Sequence capacity is unknown") { view.set_token(0, 2) }
    end
  end

  it "works with a real model context" do
    model = Llama::Model.new(MODEL_PATH)
    context = model.context

    # Create a batch with a simple token sequence
    tokens = model.vocab.tokenize("Hello, world!")
    batch = Llama::Batch.from_tokens(tokens)

    # Process the batch
    result = context.decode(batch)
    result.should be >= 0
  end
end
