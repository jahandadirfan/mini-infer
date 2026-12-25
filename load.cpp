#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <arm_neon.h>
#include <thread>
#include <atomic>
#include <functional>
#include <random>
#include <algorithm>
#include <unordered_map>

using Clock = std::chrono::high_resolution_clock;

static double secondsSince(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

double t_layers = 0.0;
double t_final  = 0.0;
int g_threads = 4;
long g_minWork = 0;

struct Config {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
};

struct Weights {
    float* token_embedding;
    float* rms_att;
    float* wq;
    float* wk;
    float* wv;
    float* wo;
    float* rms_ffn;
    float* w1;
    float* w2;
    float* w3;
    float* rms_final;
    float* freq_cos;
    float* freq_sin;
};

struct RunState {
    std::vector<float> x;            // the residual stream, dim
    std::vector<float> xb;           // scratch, dim
    std::vector<float> xb2;          // scratch, dim
    std::vector<float> hb;           // feed-forward scratch, hidden_dim
    std::vector<float> hb2;          // feed-forward scratch, hidden_dim
    std::vector<float> q;            // query, dim
    std::vector<float> att;          // attention scores, n_heads * seq_len
    std::vector<float> logits;       // output scores, vocab_size
    std::vector<float> key_cache;    // n_layers * seq_len * kv_dim
    std::vector<float> value_cache;  // n_layers * seq_len * kv_dim
};

struct Tokenizer {
    std::vector<std::string> vocab;
    std::vector<float> scores;
    int max_token_length = 0;
};

float* mapWeights(Weights& w, const Config& cfg, float* data) {
    int head_size = cfg.dim / cfg.n_heads;
    long L = cfg.n_layers;
    float* p = data;

    w.token_embedding = p;  p += (long)cfg.vocab_size * cfg.dim;
    w.rms_att         = p;  p += L * cfg.dim;
    w.wq              = p;  p += L * cfg.dim * (cfg.n_heads    * head_size);
    w.wk              = p;  p += L * cfg.dim * (cfg.n_kv_heads * head_size);
    w.wv              = p;  p += L * cfg.dim * (cfg.n_kv_heads * head_size);
    w.wo              = p;  p += L * cfg.dim * (cfg.n_heads    * head_size);
    w.rms_ffn         = p;  p += L * cfg.dim;
    w.w1              = p;  p += L * cfg.dim * cfg.hidden_dim;
    w.w2              = p;  p += L * cfg.hidden_dim * cfg.dim;
    w.w3              = p;  p += L * cfg.dim * cfg.hidden_dim;
    w.rms_final       = p;  p += cfg.dim;
    w.freq_cos        = p;  p += (long)cfg.seq_len * head_size / 2;
    w.freq_sin        = p;  p += (long)cfg.seq_len * head_size / 2;

    return p;
}

void initRunState(RunState& s, const Config& cfg) {
    int head_size = cfg.dim / cfg.n_heads;
    int kv_dim    = cfg.n_kv_heads * head_size;

    s.x.assign(cfg.dim, 0.0f);
    s.xb.assign(cfg.dim, 0.0f);
    s.xb2.assign(cfg.dim, 0.0f);
    s.hb.assign(cfg.hidden_dim, 0.0f);
    s.hb2.assign(cfg.hidden_dim, 0.0f);
    s.q.assign(cfg.dim, 0.0f);
    s.att.assign((long)cfg.n_heads * cfg.seq_len, 0.0f);
    s.logits.assign(cfg.vocab_size, 0.0f);

    long cacheSize = (long)cfg.n_layers * cfg.seq_len * kv_dim;
    s.key_cache.assign(cacheSize, 0.0f);
    s.value_cache.assign(cacheSize, 0.0f);
}

bool loadTokenizer(Tokenizer& t, const Config& cfg, const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cout << "could not open tokenizer\n";
        return false;
    }

    file.read(reinterpret_cast<char*>(&t.max_token_length), sizeof(int));

    t.vocab.resize(cfg.vocab_size);
    t.scores.resize(cfg.vocab_size);

    for (int i = 0; i < cfg.vocab_size; i++) {
        file.read(reinterpret_cast<char*>(&t.scores[i]), sizeof(float));

        int len = 0;
        file.read(reinterpret_cast<char*>(&len), sizeof(int));

        t.vocab[i].resize(len);
        file.read(t.vocab[i].data(), len);
    }

    return true;
}

void rmsnorm(float* out, const float* x, const float* weight, int n) {
    float sumSquares = 0.0f;
    for (int i = 0; i < n; i++) {
        sumSquares += x[i] * x[i];
    }

    float meanSquare = sumSquares / n;
    meanSquare += 1e-5f;

    float scale = 1.0f / sqrtf(meanSquare);

    for (int i = 0; i < n; i++) {
        out[i] = weight[i] * scale * x[i];
    }
}

void matmulRows(float* xout, const float* x, const float* w, int n, int rowStart, int rowEnd) {
    for (int i = rowStart; i < rowEnd; i++) {
        const float* row = w + (long)i * n;

        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);

        int j = 0;
        for (; j + 15 < n; j += 16) {
            a0 = vfmaq_f32(a0, vld1q_f32(row + j),      vld1q_f32(x + j));
            a1 = vfmaq_f32(a1, vld1q_f32(row + j + 4),  vld1q_f32(x + j + 4));
            a2 = vfmaq_f32(a2, vld1q_f32(row + j + 8),  vld1q_f32(x + j + 8));
            a3 = vfmaq_f32(a3, vld1q_f32(row + j + 12), vld1q_f32(x + j + 12));
        }

        float32x4_t sum = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
        float val = vaddvq_f32(sum);

        for (; j < n; j++) {
            val += row[j] * x[j];
        }
        xout[i] = val;
    }
}

struct ThreadPool {
    std::vector<std::thread> workers;
    std::atomic<int>  round{0};      // goes up by 1 for each new job
    std::atomic<int>  busy{0};       // workers still working
    std::atomic<bool> quit{false};   // true when the program is ending

    // the current job
    std::function<void(int, int)> job;
    int d = 0;
    int nThreads = 1;

    void doShare(int t) {
        int chunk = d / nThreads;
        int start = t * chunk;
        int stop  = (t == nThreads - 1) ? d : start + chunk;
        job(start, stop);
    }

    void workerLoop(int t) {
        int seen = 0;
        while (true) {
            while (round == seen) {
                if (quit) return;
            }
            seen++;
            doShare(t);
            busy--;
        }
    }

    void start(int count) {
        nThreads = count;
        for (int t = 1; t < nThreads; t++) {
            workers.emplace_back(&ThreadPool::workerLoop, this, t);
        }
    }

    void run(int d_, std::function<void(int, int)> job_) {
        d = d_;
        job = job_;
        busy = nThreads - 1;
        round++;
        doShare(0);
        while (busy > 0) {}
    }

    ~ThreadPool() {
        quit = true;
        for (auto& th : workers) {
            th.join();
        }
    }
};

ThreadPool g_pool;

void matmul(float* xout, const float* x, const float* w, int n, int d) {
    if ((long)n * d < g_minWork) {
        matmulRows(xout, x, w, n, 0, d);
    } else {
        g_pool.run(d, [&](int start, int stop) {
            matmulRows(xout, x, w, n, start, stop);
        });
    }
}

float quantizeRow(const float* in, int8_t* out, int n) {
    float biggest = 0.0f;
    for (int i = 0; i < n; i++) {
        if (fabsf(in[i]) > biggest) biggest = fabsf(in[i]);
    }
    if (biggest == 0.0f) biggest = 1.0f;

    float scale = biggest / 127.0f;
    for (int i = 0; i < n; i++) {
        out[i] = static_cast<int8_t>(roundf(in[i] / scale));
    }
    return scale;
}

struct QMatrix {
    std::vector<int8_t> q;
    std::vector<float> scale;
    int n = 0;
    int d = 0;
};

QMatrix quantizeMatrix(const float* w, int n, int d) {
    QMatrix m;
    m.n = n;
    m.d = d;
    m.q.resize((long)n * d);
    m.scale.resize(d);
    for (int i = 0; i < d; i++) {
        m.scale[i] = quantizeRow(w + (long)i * n, m.q.data() + (long)i * n, n);
    }
    return m;
}

void matmulRowsQ(float* xout, const int8_t* qx, float sx, const QMatrix& m, int rowStart, int rowEnd) {
    for (int i = rowStart; i < rowEnd; i++) {
        const int8_t* row = m.q.data() + (long)i * m.n;

        int32x4_t a0 = vdupq_n_s32(0);
        int32x4_t a1 = vdupq_n_s32(0);

        int j = 0;
        for (; j + 31 < m.n; j += 32) {
            a0 = vdotq_s32(a0, vld1q_s8(row + j),      vld1q_s8(qx + j));
            a1 = vdotq_s32(a1, vld1q_s8(row + j + 16), vld1q_s8(qx + j + 16));
        }
        int32_t sum = vaddvq_s32(vaddq_s32(a0, a1));

        for (; j < m.n; j++) {
            sum += row[j] * qx[j];
        }
        xout[i] = sum * m.scale[i] * sx;
    }
}

void matmulQ(float* xout, const float* x, const QMatrix& m) {
    std::vector<int8_t> qx(m.n);
    float sx = quantizeRow(x, qx.data(), m.n);

    if ((long)m.n * m.d < g_minWork) {
        matmulRowsQ(xout, qx.data(), sx, m, 0, m.d);
    } else {
        g_pool.run(m.d, [&](int start, int stop) {
            matmulRowsQ(xout, qx.data(), sx, m, start, stop);
        });
    }
}

bool g_int8 = false;
QMatrix g_qEmb;

struct QLayer {
    QMatrix wq, wk, wv, wo, w1, w2, w3;
};

std::vector<QLayer> g_qLayers;

void mul(float* xout, const float* x, const float* w, const QMatrix& m, int n, int d) {
    if (g_int8) {
        matmulQ(xout, x, m);
    } else {
        matmul(xout, x, w, n, d);
    }
}

void softmax(float* x, int n) {
    float maxVal = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] > maxVal) {
            maxVal = x[i];
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - maxVal);
        sum += x[i];
    }

    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) {
        x[i] *= inv;
    }
}

void rope(float* vec, const float* freq_cos, const float* freq_sin,
          int pos, int heads, int head_size) {
    const float* cosRow = freq_cos + (long)pos * (head_size / 2);
    const float* sinRow = freq_sin + (long)pos * (head_size / 2);

    for (int h = 0; h < heads; h++) {
        float* v = vec + h * head_size;
        for (int i = 0; i < head_size; i += 2) {
            float c  = cosRow[i / 2];
            float s  = sinRow[i / 2];
            float v0 = v[i];
            float v1 = v[i + 1];
            v[i]     = v0 * c - v1 * s;
            v[i + 1] = v0 * s + v1 * c;
        }
    }
}

void attention(RunState& s, const Config& cfg, int layer, int pos) {
    int head_size = cfg.dim / cfg.n_heads;
    int kv_dim    = cfg.n_kv_heads * head_size;
    int kv_mul    = cfg.n_heads / cfg.n_kv_heads;
    float invSqrt = 1.0f / sqrtf((float)head_size);

    long loff = (long)layer * cfg.seq_len * kv_dim;
    const float* keyCache = s.key_cache.data() + loff;
    const float* valCache = s.value_cache.data() + loff;

    for (int h = 0; h < cfg.n_heads; h++) {
        const float* q = s.q.data()  + h * head_size;
        float* att     = s.att.data() + (long)h * cfg.seq_len;
        float* out     = s.xb.data()  + h * head_size;

        for (int t = 0; t <= pos; t++) {
            const float* k = keyCache + (long)t * kv_dim + (h / kv_mul) * head_size;
            float score = 0.0f;
            for (int i = 0; i < head_size; i++) {
                score += q[i] * k[i];
            }
            att[t] = score * invSqrt;
        }

        softmax(att, pos + 1);

        for (int i = 0; i < head_size; i++) {
            out[i] = 0.0f;
        }

        for (int t = 0; t <= pos; t++) {
            const float* v = valCache + (long)t * kv_dim + (h / kv_mul) * head_size;
            float a = att[t];
            for (int i = 0; i < head_size; i++) {
                out[i] += a * v[i];
            }
        }
    }
}


float* forward(RunState& s, const Weights& w, const Config& cfg, int token, int pos) {
    int head_size = cfg.dim / cfg.n_heads;
    int kv_dim    = cfg.n_kv_heads * head_size;

    const float* row = w.token_embedding + (long)token * cfg.dim;
    for (int i = 0; i < cfg.dim; i++) {
        s.x[i] = row[i];
    }

    auto tL = Clock::now();
    for (int l = 0; l < cfg.n_layers; l++) {
        const QLayer& ql = g_qLayers[l];                                    // part 3

        rmsnorm(s.xb.data(), s.x.data(), w.rms_att + (long)l * cfg.dim, cfg.dim);

        long loff = (long)l * cfg.seq_len * kv_dim;
        float* kRow = s.key_cache.data()   + loff + (long)pos * kv_dim;
        float* vRow = s.value_cache.data() + loff + (long)pos * kv_dim;

        // query, key, value
        mul(s.q.data(), s.xb.data(), w.wq + (long)l * cfg.dim * cfg.dim, ql.wq, cfg.dim, cfg.dim);
        mul(kRow,       s.xb.data(), w.wk + (long)l * cfg.dim * kv_dim,  ql.wk, cfg.dim, kv_dim);
        mul(vRow,       s.xb.data(), w.wv + (long)l * cfg.dim * kv_dim,  ql.wv, cfg.dim, kv_dim);

        rope(s.q.data(), w.freq_cos, w.freq_sin, pos, cfg.n_heads,    head_size);
        rope(kRow,       w.freq_cos, w.freq_sin, pos, cfg.n_kv_heads, head_size);

        attention(s, cfg, l, pos);

        // attention output
        mul(s.xb2.data(), s.xb.data(), w.wo + (long)l * cfg.dim * cfg.dim, ql.wo, cfg.dim, cfg.dim);
        for (int i = 0; i < cfg.dim; i++) {
            s.x[i] += s.xb2[i];
        }

        rmsnorm(s.xb.data(), s.x.data(), w.rms_ffn + (long)l * cfg.dim, cfg.dim);

        // feed-forward, going up to hidden_dim
        mul(s.hb.data(),  s.xb.data(), w.w1 + (long)l * cfg.dim * cfg.hidden_dim, ql.w1, cfg.dim, cfg.hidden_dim);
        mul(s.hb2.data(), s.xb.data(), w.w3 + (long)l * cfg.dim * cfg.hidden_dim, ql.w3, cfg.dim, cfg.hidden_dim);

        for (int i = 0; i < cfg.hidden_dim; i++) {
            float val = s.hb[i];
            val *= 1.0f / (1.0f + expf(-val));
            val *= s.hb2[i];
            s.hb[i] = val;
        }

        // feed-forward, coming back down to dim
        mul(s.xb.data(), s.hb.data(), w.w2 + (long)l * cfg.hidden_dim * cfg.dim, ql.w2, cfg.hidden_dim, cfg.dim);
        for (int i = 0; i < cfg.dim; i++) {
            s.x[i] += s.xb[i];
        }
    }
    t_layers += secondsSince(tL);

    rmsnorm(s.x.data(), s.x.data(), w.rms_final, cfg.dim);

    auto tF = Clock::now();
    if (g_int8) {
        matmulQ(s.logits.data(), s.x.data(), g_qEmb);
    } else {
        matmul(s.logits.data(), s.x.data(), w.token_embedding, cfg.dim, cfg.vocab_size);
    }
    t_final += secondsSince(tF);

    return s.logits.data();
}

void printToken(const Tokenizer& t, int token, int prevToken) {
    const char* p = t.vocab[token].c_str();

    // after <s>, sentencepiece strips one leading space
    if (prevToken == 1 && p[0] == ' ') {
        p++;
    }

    unsigned int byteVal;
    if (sscanf(p, "<0x%02X>", &byteVal) == 1) {
        std::cout << static_cast<char>(byteVal);
    } else {
        std::cout << p;
    }
    std::cout << std::flush;
}

std::vector<int> encode(const Tokenizer& t, const std::string& text) {
    // look up an id from its text
    std::unordered_map<std::string, int> ids;
    for (size_t i = 0; i < t.vocab.size(); i++) {
        ids[t.vocab[i]] = (int)i;
    }

    // 1. split into single characters
    std::vector<int> toks = {1};
    std::string s = " " + text;
    size_t i = 0;
    while (i < s.size()) {
        size_t len = 1;
        while (i + len < s.size() && (s[i + len] & 0xC0) == 0x80) len++;
        std::string ch = s.substr(i, len);

        if (ids.count(ch)) {
            toks.push_back(ids[ch]);
        } else {
            for (unsigned char b : ch) toks.push_back(b + 3);
        }
        i += len;
    }

    // 2. keep gluing the best pair of neighbours
    while (true) {
        float bestScore = -1e10f;
        int bestId = -1;
        size_t bestAt = 0;

        for (size_t k = 1; k + 1 < toks.size(); k++) {
            auto it = ids.find(t.vocab[toks[k]] + t.vocab[toks[k + 1]]);
            if (it != ids.end() && t.scores[it->second] > bestScore) {
                bestScore = t.scores[it->second];
                bestId = it->second;
                bestAt = k;
            }
        }
        if (bestId == -1) break;

        toks[bestAt] = bestId;
        toks.erase(toks.begin() + bestAt + 1);
    }
    return toks;
}

int argmax(const float* v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

std::mt19937 g_rng(std::random_device{}());

int sample(float* logits, int n, float temperature, float topp) {
    if (temperature == 0.0f) return argmax(logits, n);

    for (int i = 0; i < n; i++) {
        logits[i] /= temperature;
    }
    softmax(logits, n);

    // keep the words that could matter, best first
    std::vector<std::pair<float, int>> words;
    float tiny = (1.0f - topp) / (n - 1);
    for (int i = 0; i < n; i++) {
        if (logits[i] >= tiny) words.push_back({logits[i], i});
    }
    std::sort(words.begin(), words.end(), std::greater<>());

    // take words until they add up to topp
    float kept = 0.0f;
    size_t count = 0;
    do {
        kept += words[count].first;
        count++;
    } while (count < words.size() && kept < topp);

    // roll the dice among those only
    float dice = std::uniform_real_distribution<float>(0.0f, kept)(g_rng);
    float total = 0.0f;
    for (size_t i = 0; i < count; i++) {
        total += words[i].first;
        if (dice < total) return words[i].second;
    }
    return words[count - 1].second;
}

int main(int argc, char** argv) {
    if (argc > 1) {
        g_threads = std::stoi(argv[1]);
    }
    if (argc > 2) {
        g_minWork = std::stol(argv[2]);
    }
    std::ifstream file("stories15M.bin", std::ios::binary);
    if (!file) {
        std::cout << "could not open file\n";
        return 1;
    }

    Config cfg;
    file.read(reinterpret_cast<char*>(&cfg), sizeof(Config));

    std::cout << "dim:        " << cfg.dim        << "\n";
    std::cout << "hidden_dim: " << cfg.hidden_dim << "\n";
    std::cout << "n_layers:   " << cfg.n_layers   << "\n";
    std::cout << "n_heads:    " << cfg.n_heads    << "\n";
    std::cout << "n_kv_heads: " << cfg.n_kv_heads << "\n";
    std::cout << "vocab_size: " << cfg.vocab_size << "\n";
    std::cout << "seq_len:    " << cfg.seq_len    << "\n";

    file.seekg(0, std::ios::end);
    long fileSize = file.tellg();
    long numFloats = (fileSize - sizeof(Config)) / sizeof(float);

    std::vector<float> weights(numFloats);
    file.seekg(sizeof(Config), std::ios::beg);
    file.read(reinterpret_cast<char*>(weights.data()), numFloats * sizeof(float));

    Weights w;
    mapWeights(w, cfg, weights.data());

    g_qLayers.resize(cfg.n_layers);

    if (argc > 3 && std::stoi(argv[3]) == 1) {
        g_int8 = true;
        g_qEmb = quantizeMatrix(w.token_embedding, cfg.dim, cfg.vocab_size);

        int kv_dim = cfg.n_kv_heads * (cfg.dim / cfg.n_heads);
        for (int l = 0; l < cfg.n_layers; l++) {
            QLayer& ql = g_qLayers[l];
            ql.wq = quantizeMatrix(w.wq + (long)l * cfg.dim * cfg.dim,        cfg.dim, cfg.dim);
            ql.wk = quantizeMatrix(w.wk + (long)l * cfg.dim * kv_dim,         cfg.dim, kv_dim);
            ql.wv = quantizeMatrix(w.wv + (long)l * cfg.dim * kv_dim,         cfg.dim, kv_dim);
            ql.wo = quantizeMatrix(w.wo + (long)l * cfg.dim * cfg.dim,        cfg.dim, cfg.dim);
            ql.w1 = quantizeMatrix(w.w1 + (long)l * cfg.dim * cfg.hidden_dim, cfg.dim, cfg.hidden_dim);
            ql.w2 = quantizeMatrix(w.w2 + (long)l * cfg.hidden_dim * cfg.dim, cfg.hidden_dim, cfg.dim);
            ql.w3 = quantizeMatrix(w.w3 + (long)l * cfg.dim * cfg.hidden_dim, cfg.dim, cfg.hidden_dim);
        }
        std::cout << "\n(int8 weights)\n";
    }

    RunState s;
    initRunState(s, cfg);

    Tokenizer tok;
    if (!loadTokenizer(tok, cfg, "tokenizer.bin")) {
        return 1;
    }

    int token = 1;
    int pos   = 0;
    int steps = 256;

    g_pool.start(g_threads);

    bool test = argc > 4 && std::string(argv[4]) == "test";
    float temperature = 0.0f;
    bool dump = argc > 4 && std::string(argv[4]) == "dump";
    if (argc > 4 && !test && !dump) temperature = std::stof(argv[4]);

    float topp = 0.9f;
    if (argc > 5) topp = std::stof(argv[5]);

    std::vector<int> prompt = {1};
    if (argc > 6) prompt = encode(tok, argv[6]);
    if ((int)prompt.size() >= cfg.seq_len) {
        std::cout << "prompt is too long\n";
        return 1;
    }

    if (dump) {
        std::ofstream tokenFile("tokens.bin", std::ios::binary);
        std::ofstream logitFile("logits.bin", std::ios::binary);

        int id = 1;
        for (int p = 0; p < cfg.seq_len; p++) {
            float* logits = forward(s, w, cfg, id, p);
            tokenFile.write(reinterpret_cast<char*>(&id), sizeof(int));
            logitFile.write(reinterpret_cast<char*>(logits), cfg.vocab_size * sizeof(float));

            id = argmax(logits, cfg.vocab_size);
            if (id == 1 || id == 2) break;
        }
        std::cout << "saved tokens.bin and logits.bin\n";
        return 0;
    }

    if (test) {
        // float writes the story
        g_int8 = false;
        std::vector<int> story = {1};
        while ((int)story.size() < cfg.seq_len) {
            int p = (int)story.size() - 1;
            int next = argmax(forward(s, w, cfg, story[p], p), cfg.vocab_size);
            if (next == 1 || next == 2) break;
            story.push_back(next);
        }

        // int8 reads it and guesses each next word
        g_int8 = true;
        int total = (int)story.size() - 1;
        int same  = 0;
        for (int p = 0; p < total; p++) {
            int guess = argmax(forward(s, w, cfg, story[p], p), cfg.vocab_size);
            if (guess == story[p + 1]) {
                same++;
            } else {
                std::cout << "word " << p + 1 << ": float '" << tok.vocab[story[p + 1]]
                          << "'  int8 '" << tok.vocab[guess] << "'\n";
            }
        }

        std::cout << "\nagreed on " << same << " of " << total
                  << " (" << 100.0 * same / total << "%)\n";
        return 0;
    }

    std::cout << "\n--- generating ---\n";

    auto start = Clock::now();
    int generated = 0;

    while (pos < steps) {
        float* logits = forward(s, w, cfg, token, pos);

        int next;
        if (pos + 1 < (int)prompt.size()) {
            next = prompt[pos + 1];
        } else {
            next = sample(logits, cfg.vocab_size, temperature, topp);
        }

        if (next == 1 || next == 2) {
            break;
        }

        printToken(tok, next, token);

        token = next;
        pos++;
        generated++;
    }

    auto finish = std::chrono::high_resolution_clock::now();
    double seconds = std::chrono::duration<double>(finish - start).count();

    std::cout << "\n\ntokens generated: " << generated << "\n";
    std::cout << "seconds:          " << seconds << "\n";
    std::cout << "tokens/sec:       " << generated / seconds << "\n";

    std::cout << "\nlayers:   " << t_layers << "s  ("
              << 100.0 * t_layers / seconds << "%)\n";
    std::cout << "final:    " << t_final  << "s  ("
              << 100.0 * t_final  / seconds << "%)\n";
    std::cout << "other:    " << (seconds - t_layers - t_final) << "s  ("
              << 100.0 * (seconds - t_layers - t_final) / seconds << "%)\n";

    return 0;
}