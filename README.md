# mini-infer

A transformer inference engine written from scratch in C++. No PyTorch, no
ONNX, no BLAS, no safety net. Just the standard library, ARM's SIMD
instructions and arithmetic.

It loads a 15M-parameter Llama-architecture model out of a raw binary file,
points thirteen pointers at the right places in a 60 MB float array, and runs a
full autoregressive generation loop until a story comes out.

It started at 19 tokens per second. It now does about 1,900 with int8 weights,
which is 103 times faster, and it still agrees with the original model on 98% of
its word choices.

```
Once upon a time, there was a little girl named Lily. She loved to play outside
in the sunshine. One day, she saw a big, red ball in the sky. It was the sun!
She thought it was so pretty.

Lily wanted to play with the ball, but it was too high up in the sky. She tried
to jump and reach it, but she couldn't. Then, she had an idea. She would use a
stick to knock the ball down.
...
```

The stick is too short. A man with a longer stick resolves the situation. The
model was trained exclusively on children's stories and it shows.

## Build and run

```bash
# weights (~60 MB) and tokenizer
curl -L -o stories15M.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
curl -L -o tokenizer.bin https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin

clang++ -std=c++17 -Wall -O2 load.cpp -o load
./load
```

You need an ARM chip, such as any Apple Silicon Mac, because `matmul` uses NEON
instructions. Do not forget `-O2`. Leaving it out is very educational and very
slow.

By default it uses 4 threads and float weights. The options go on the end, in
this order:

| command | what it does |
|---|---|
| `./load` | 4 threads, float weights |
| `./load 6` | 6 threads |
| `./load 4 0 1` | 4 threads, int8 weights (the fast one) |
| `./load 4 0 1 0.8` | the same, with temperature 0.8, so every run is a new story |
| `./load 4 0 1 0.8 0.9` | the same, with top-p 0.9 (which is also the default) |
| `./load 4 0 1 0.8 0.9 "The dragon was"` | the same, continuing your sentence |
| `./load 4 0 1 test` | checks how often int8 agrees with float |
| `./load 4 0 0 dump` | saves every output score, for comparing with PyTorch |

The second number is the smallest `matmul` worth sharing between threads. 0
means share everything.

The `.bin` files are gitignored. 60 MB of float32 is model data, not source
code, and committing it would be a crime against everyone who clones this.

## The model

`stories15M.bin` is a 28-byte header followed by 15,204,000 float32 values in
a specific order that you simply have to know. There is no schema. There is no
metadata. There is a header and then there is vibes.

| field | value |
|---|---|
| dim | 288 |
| hidden_dim | 768 |
| n_layers | 6 |
| n_heads | 6 |
| n_kv_heads | 6 |
| vocab_size | 32000 |
| seq_len | 256 |

## How it is put together

| function | what it does |
|---|---|
| `mapWeights` | walks the flat float buffer, aims 13 tensor pointers at the right offsets |
| `initRunState` | allocates scratch buffers and the KV cache |
| `loadTokenizer` | reads 32,000 variable-length vocabulary entries, one at a time, because it has no choice |
| `rmsnorm` | root-mean-square normalisation |
| `matmulRows` | matrix-vector product for a range of rows, 16 floats at a time with NEON |
| `ThreadPool` | starts the worker threads once and hands them rows to do |
| `matmul` | sends a matmul to the pool, or runs it on one core if it is below a size cutoff |
| `quantizeMatrix` | squeezes a table of floats into one byte each, with one scale per row |
| `matmulQ` | the int8 version of `matmul` |
| `softmax` | numerically stable softmax |
| `rope` | rotary position embedding |
| `attention` | per-head scores, softmax, weighted sum over the KV cache |
| `forward` | one token through all 6 layers |
| `sample` | picks the next token, using temperature and top-p |
| `encode` | turns your prompt into token ids (BPE) |
| `printToken` | turns a token id back into characters |
| `main` | the generation loop |

---

# What I learned building this

## A model file is not a mystery, it is an offset calculation

I expected "loading a model" to involve parsing. It does not. You read a
28-byte header, slurp 60 MB of float32 into one contiguous buffer, and then
compute thirteen offsets into it. That is the entire operation. The weights
arrive already in the layout the maths wants, which feels like cheating until
you realise someone had to choose that layout on purpose.

The proof it worked is arithmetic. All thirteen tensor sizes must sum to
exactly the number of floats in the file:

```
floats used:    15204000
floats in file: 15204000
```

Get one tensor size wrong and every pointer after it lands somewhere in the
middle of its predecessor. Nothing crashes. Nothing warns you. You simply get
confident nonsense, which is the worst possible failure mode and the theme of
this entire project.

## A byte is a number and its meaning is a choice

`reinterpret_cast<char*>` is all over the loading code and it does not convert
anything. It lies about what the bytes are, and the bytes go along with it.

The same four bytes are the integer `10`, the character `'\n'`, or the float
`1.4e-44`. Nothing in memory knows which one it is. `file.read` only wants to
hear "bytes, starting here, this many of them", and the cast is how you phrase
that about a struct.

The tokenizer makes the same joke from the other direction: it stores raw bytes
as the literal six-character text `<0x0A>`, so my first working output had
`<0x0A>` printed where every paragraph break should have been. Decoding means
spotting that pattern and turning the number 10 back into an actual newline.

## Row-major indexing is the whole trick

A 2D matrix in memory is a 1D array and `row * num_cols + col` is the entire
translation layer. Once that landed, every tensor became indexable: layer `l`
of a weight sits at `base + l * rows * cols`, KV cache position `t` sits at
`cache + t * kv_dim`.

Nothing is nested. Nothing is an object. It is offsets all the way down.

## Two files, two completely different loading strategies

The weights file reads in a single `file.read` because every record is the same
size, so you can compute where anything is.

The tokenizer file cannot do this, because each entry carries its own length.
You must read the length before you can read the text, and there is no way to
know where entry 500 starts without having read the 499 entries in front of it.
Same language, same file API, totally different approach — and the only thing
that changed was whether the record size is known in advance.

## Why RMSNorm instead of normal normalisation

Standard normalisation subtracts the mean, then divides by the standard
deviation. RMSNorm skips the mean entirely and divides by the root mean square.

One pass instead of two. It turns out the centring was mostly ceremonial. This
runs 13 times per token (twice per layer, plus once at the end), so a small
simplification gets repeated thousands of times per story.

## RoPE: relative position falling out of absolute rotation

Rotary embeddings treat each pair of dimensions inside a head as a 2D point and
rotate it by an angle proportional to the token's position. Different pairs
rotate at different speeds — the fast ones encode local relationships, the slow
ones encode distant ones.

Here is the part that made me sit back. Attention takes a dot product between a
query at position `i` and a key at position `j`. Both have been rotated by
their own absolute positions. What survives that dot product depends only on
`i - j`. You get relative position for free, out of absolute rotation, without
ever computing a difference. Somebody was very pleased with themselves the day
they worked that out, and fairly so.

At position 0 the rotation is nothing at all, which is why `freq_cos` row 0 is
all 1s and `freq_sin` row 0 is all 0s. Checking that was how I found out my
tables were right.

## The KV cache is the only reason this finishes

Attention at position `t` needs the keys and values of every token from 0 to
`t`. Without a cache, generating token 200 means recomputing 200 tokens' worth
of keys and values, and then token 201 cheerfully does all of it again.
Generation gets quadratically slower as the story gets longer, which is a
delightful property for a storytelling program to have.

The cache turns this into: compute one token's K and V, write them into slot
`pos`, read slots `0..pos` straight out of memory. Cost per token becomes
roughly flat. For this model it is
`2 × n_layers × seq_len × kv_dim = 884,736` floats. The 2 is there because keys
and values each need their own cache.

## Making it 103 times faster

Measured on a MacBook Pro with an M1 Pro (6 fast cores, 2 efficiency cores),
with the story printing to the terminal. The rows marked * are the middle of five
runs and the rest are single runs. Runs vary, so treat small differences with
suspicion.

| version | tokens/sec | vs. start |
|---|---|---|
| no compiler optimisation | 18.8 | 1× |
| `-O2` | 110.8 | 5.9× |
| four separate running totals | 224.4 | 11.9× |
| four NEON registers | 520.5 | 27.6× |
| 6 new threads per token, last `matmul` only | 736 | 39× |
| 6 threads in a pool, last `matmul` only | 819 | 43× |
| 4 threads in a pool, every `matmul` * | 876 | 46× |
| int8, last `matmul` only | 1,181 | 63× |
| int8, every `matmul` * | 1,939 | 103× |

Every float version told the same story, word for word, which matters. A fast
wrong answer is just a wrong answer with better posture. The int8 versions are
allowed to differ, so they get their own exam below.

**Step 1: ask the compiler to try.** By default, clang translates code almost
literally, fetching every variable from memory and putting it back again after
each use. `-O2` tells it to stop doing that. One flag, 5.9×.

**Step 2: find the slow part.** I timed the engine in pieces before touching
anything. More than half the time was one single `matmul`: the last one, which
scores all 32,000 words in the vocabulary. That surprised me until I counted.
The embedding table it multiplies by is 61% of the whole model.

**Step 3: stop queueing.** `matmul` multiplies pairs of numbers and adds them to
a running total. With one total, every addition has to wait for the previous one
to finish, like a shop with a single till. The CPU can work on several additions
at once, but only if they do not depend on each other. So I opened four tills:
four separate totals, combined at the end. Another 2×.

**Step 4: let each till serve four people.** A NEON register holds four floats,
and one instruction multiplies and adds all four. When I read the assembly, the
compiler had already packed my four totals into a single register, which was
clever, and also meant there was one queue again. Writing the NEON code by hand
with four registers fixed that: 16 floats per loop, in four independent queues.
Another 2.3×.

**Step 5: get more people.** Each row of a `matmul` is its own sum, so different
cores can do different rows without talking to each other. My first version hired
new threads for every token, worked them for about half a millisecond, and fired
them. This is a bad way to run a shop and, it turns out, a CPU.

**Step 6: stop firing them.** A thread pool starts the workers once and keeps
them. Between jobs they check a counter over and over, which wastes power but
means they react almost instantly. That made it worth sharing out even the small
`matmul`s inside the layers.

The compiler does not do steps 3 and 4 fully by itself because floating-point
addition gives slightly different answers in a different order, and it is not
allowed to change my answers without permission. I gave myself permission, then
checked the story.

## int8: making the weights four times smaller

Each weight is a float, which takes 4 bytes. An int8 takes 1. The catch is that
an int8 can only hold whole numbers from -128 to 127, and the weights are small
decimals.

So I measure them with a ruler. For each row, find the largest weight, divide it
by 127, and call that one mark. Then store every weight as its nearest mark.
`0.0217` becomes `26`, and multiplying by the size of a mark turns it back into
roughly `0.0217`. Each row gets its own ruler, so one enormous weight can only
ruin its own neighbours.

This helps twice. One ARM instruction multiplies and adds 16 pairs of int8s, up
from 4 floats, and there are four times fewer bytes to fetch. On one thread, the
biggest `matmul` got almost 6× faster rather than 4×, probably because the table
shrank from 37 MB to 9 MB and most of it now fits in the chip's cache.

Middle of five runs, in tokens/sec:

| | story hidden | story on screen |
|---|---|---|
| float | 1,119 | 857 |
| int8 | 2,250 | 1,939 |

**Did I break the model?** Rounding every weight should worry you. Comparing the
two stories does not help, because one different word changes everything after
it. So int8 reads the float version's story and, at every word, says what it
would have written next.

It agreed on **217 of 221 words (98.2%)**. These are the four it changed:

| float | int8 |
|---|---|
| red | dark |
| had | saw |
| knock | get |
| ! | and |

All perfectly reasonable. The first one is why the int8 story is about a dark
cloud instead of a red ball: one word changed, and Lily's entire afternoon went
with it.

This is one story, so 98% is encouraging rather than conclusive.

## I was wrong about the bottleneck

Everyone says inference is memory-bound: the CPU waits for weights to arrive
from RAM. An earlier version of this README said so too, with great confidence
and no measurements.

Then I measured. The early versions were nowhere near the limits of memory. They
were slow because of how the instructions were arranged, which is why
rearranging them made the engine so much faster without reading a single byte
less.

Memory does matter more as the code improves, so this time I measured first. I
let the threads run the final `matmul` over and over without stopping. One thread
read weights at 52 GB/s, four managed 117, and six managed 129. The last two
threads barely helped, which looks a lot like RAM running out.

## More threads is not the same as more speed

My laptop has 6 fast cores, so I used 6 threads. Then I tested it properly, five
runs each. These are the middle results in tokens/sec, with the slowest in
brackets:

| threads | story hidden | story on screen |
|---|---|---|
| 4 | 1,101 (1,021) | 876 (875) |
| 5 | 1,064 (1,060) | 891 (711) |
| 6 | 1,126 (911) | 788 (617) |

With 6 threads, printing the story made the engine about 30% slower. Every
`matmul` has to wait for its slowest thread. My best explanation is that the
terminal needs a core too, and when all the fast ones are taken, somebody gets
interrupted and everybody waits.

Four threads is about as fast when hidden, faster than six on screen, and much
steadier. So the default is 4, and the other two fast cores are free to watch.

## Things C++ made me understand by hurting me

**Stack vs heap.** I declared `float weights[15000000]`. That is 60 MB on an
8 MB stack. The segfault was instantaneous and, in hindsight, generous. Large
buffers go on the heap via `std::vector` or `new`. This was the first error of
my life that taught me something about memory rather than about syntax.

**Integer overflow in index arithmetic.** `n_layers × seq_len × kv_dim` is
perfectly harmless at this scale and overflows a 32-bit `int` on a big model
with a long context. The cast must go on the *first* operand —
`(long)a * b * c`, never `(long)(a * b * c)` — because widening a number after
it has already wrapped around just gives you a wider wrong answer.

**References vs pointers vs values.** `const Tokenizer&` instead of
`Tokenizer` is the difference between zero copies and copying 32,000 strings
per token generated. `const` is a promise the compiler actually enforces, which
makes it the rare kind.

**Numerical stability is not optional.** Softmax subtracts the maximum logit
before exponentiating. Skip it and `expf` overflows to infinity, infinity
divided by infinity gives NaN, and NaN propagates through everything downstream
with great enthusiasm. The subtraction is mathematically a no-op and
practically load-bearing.

## Rolling the dice

Always picking the likeliest word gives the same story every time. Sampling
rolls a weighted dice instead, and **temperature** decides how brave it is. At 0
it always takes the favourite. At 0.8 I got a hunter who falls over, loses a deer
and finds fruit. At 1.5 I got "Partyopfows!" and a little Python.

The trouble is that the vocabulary has 32,000 pieces and most are nonsense at any
given moment. Each has a tiny chance, but thousands of tiny chances add up.
**Top-p** fixes this by keeping only the likeliest words that together cover 90%
of the chance, and throwing the rest away before rolling.

It also taught me about sorting. Top-p has to sort the words, and sorting all
32,000 dropped the engine from about 2,000 tokens/sec to 378. Skipping the words
too unlikely to ever make the cut brought it straight back.

## Taking requests

Before the model can continue your sentence, the sentence has to become token
ids. The method is called BPE, and it works like letter tiles: chop the text into
single characters, then keep gluing neighbours together, best score first, until
nothing else fits. "Once" ends up as one piece. "dragon" becomes "drag" and "on",
because the vocabulary has no single entry for dragons, which feels like an
oversight.

The model then reads your prompt one token at a time. I throw away its guesses
and keep only the notes it leaves in the KV cache. That part is called
**prefill**. Writing new words afterwards is called **decode**.

I asked for "The dragon was" and got a dragon looking for a place to live. I
asked for "Lily found a robot and" and got this advice from Lily's mother:

> It can break if you break it.

## Debugging things that refuse to crash

Almost none of the interesting bugs here crash. A wrong weight offset, a
mis-indexed attention head, RoPE rotating the wrong pairs — every one of them
produces grammatical, fluent, completely wrong output. C++ will not stop you.
It will hand you a story about a girl who is inexplicably sad and let you work
out why.

So every stage got checked against something verifiable before I moved on:

- **weight offsets** → float count must land exactly on the end of the file
- **`rmsnorm`** → hand-computed output on a four-element input
- **`matmul`** → a 2×3 example worked out on paper
- **`softmax`** → output must sum to 1
- **RoPE tables** → row 0 must be all 1s for cosine and all 0s for sine
- **forward pass** → a finite, sane logit instead of NaN
- **the first token** → token 9038 decoding to `" Once"`
- **the whole engine** → a story that stays coherent to the end

The first token is my favourite. The model has read nothing but children's
stories, so it believes with total conviction that all text in the universe
begins with "Once". Getting that out of 32,000 options was the first sign of
life.

It was not proof, though. At position 0, RoPE rotates by nothing and the KV
cache has no history to get wrong, so neither had really been tested. The
coherent story is what tested them.

I got "Once". Then I got the whole story.

Then I checked it properly. I gave the same 222 tokens to the original PyTorch
model from llama2.c and compared all 7.1 million output scores with those from my
float engine. The biggest difference was **0.000034**, which is just rounding,
and both picked the same top word every single time.

---

## Current limitations

- **Slow reader.** It reads prompts one token at a time, while serious engines
  read many at once.
- **Short attention span.** The prompt and the story together must fit in 256
  tokens.
- **int8 does not save memory yet.** The program still loads the float weights
  and makes the small copy from them, so for now it keeps both.
- **One exam question.** The int8 check uses a single story.
- **Impatient threads.** Idle workers spin instead of sleeping. That is fine for
  a short story and rude for a server.
- **ARM only.** The NEON code does not compile on Intel or AMD chips.
- **One sequence at a time.** No batching.

## Roadmap

- [x] Weight loading and tensor mapping
- [x] Tokenizer loading and decoding
- [x] RMSNorm, matmul, softmax, RoPE
- [x] Multi-head attention with KV cache
- [x] SwiGLU feed-forward network
- [x] Greedy generation loop
- [x] Throughput measurement (tokens/sec) and profiling
- [x] Temperature and top-p sampling
- [x] BPE encoder, so it takes requests
- [x] NEON SIMD in `matmul`
- [x] Multithreading with a thread pool
- [x] int8 quantization
- [ ] Continuous batching

## Credits

Weights are Andrej Karpathy's
[tinyllamas](https://huggingface.co/karpathy/tinyllamas); the binary format and
the tokenizer come from his [llama2.c](https://github.com/karpathy/llama2.c).
The engine itself is my own implementation, written to find out how inference
actually works rather than to reinvent anything. llama2.c told me where the
bytes were. Everything that happens to them afterwards is mine, including the
bugs.
