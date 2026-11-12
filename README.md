# LLM-deconstruction

物性物理・統計物理・神経科学の考え方をアルゴリズムに移植し、LLMの推論コスト（メモリ帯域・KVキャッシュ・逐次性）を減らせるか検証するプロジェクト。

- 仮説と計画: [HANDOFF.md](HANDOFF.md)
- 新規性の調査結果: [docs/NOVELTY.md](docs/NOVELTY.md)
- 教材（物理→ML）: [docs/LEARNING.md](docs/LEARNING.md)
- 実験1の設計: [experiments/exp1_floquet/DESIGN.md](experiments/exp1_floquet/DESIGN.md)

## MacBook (Apple Silicon) での実行

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # torch は MPS 対応版が入る
pytest -q                                # 30秒程度の健全性チェック

# 実験1: まず全体を通す（数分）
python -m experiments.exp1_floquet.run --profile smoke
python -m experiments.exp1_floquet.analyze --dir results/exp1_floquet/smoke

# 本番（順に）
python -m experiments.exp1_floquet.run --profile alpha_sweep      # P2
python -m experiments.exp1_floquet.run --profile disorder_sweep   # P1, P3
python -m experiments.exp1_floquet.run --profile cross
```

- デバイスは自動選択（cuda → mps → cpu）。`configs/exp1_floquet.yaml` の `device` で固定できる。
- MPSで未対応の演算が出たら `PYTORCH_ENABLE_MPS_FALLBACK=1` を付けて実行する。
- 途中で止めても、再実行すると終わった条件は飛ばす。

## 実験2：学習済みループ型LLMの減衰付き反復（β スイープ）

手順と判定ルールは [results/exp2_pretrained/SUMMARY.md](results/exp2_pretrained/SUMMARY.md) の末尾。
最初に必ず `python -m experiments.exp2_pretrained.run --model ouro --check-native` で、自前のループが Ouro 本来のループと一致することを確かめる。

## 構成

```
configs/                 実験ごとのYAML
src/models/              ループ型Transformer（無秩序の5条件）
src/tasks/               合成タスク（パリティ、k-hop、逆順加算）
src/metrics/             有効ランク、IPR、崩壊点 L*
experiments/exp1_floquet run.py（学習・評価）, analyze.py（P1〜P3の検定と図）
results/                 CSVと図（実行後に生成）
tests/                   健全性チェック
.claude/skills/          教育用スキル physics-ml-tutor
```
