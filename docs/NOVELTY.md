# 新規性調査（2026-11-09、打ち切り版）

調査範囲：Web検索6本で打ち切り（依頼者の指示）。T-1 を最優先に、D-2 を少し調べた。それ以外は **未調査**。
「見つからなかった」は「存在しない」ではない。論文化する前に、検索を追加すること。

## T-1 フロケ加熱／MBL／前熱化 ×ループ型Transformer

### 判定：**現象と対策は既存が多い。物理の枠組みと特定の予測は、調べた範囲では見当たらない（一部新規）**

**既存（崩壊現象そのものと、その対策）**
- Geiping et al., "Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach", NeurIPS 2025, arXiv:2502.05171。ループの深さをテスト時に増やす。ランダムな初期状態とループ数のランダム化で学習。
- Two-Scale Latent Dynamics for Recurrent-Depth Transformers, arXiv:2509.23314。ブロックを適用するたびに**ランダムノイズを注入**（＝本計画の temporal_annealed に近い）。
- Labovich, "Stability and Generalization in Looped Transformers", arXiv:2604.15259（NeurIPS 2026 ポスター）。**固定点に収束するモデルは追加ループで劣化しない**。外側の正規化が必要。
- A Mechanistic Analysis of Looped Reasoning Language Models, arXiv:2604.11791。固定点に達しないモデルは未知のループ数で不安定。Ouro は外挿で劣化。
- Parcae, arXiv:2604.12946。線形近似で、**入力注入パラメータのスペクトルノルムが大きいこと**が不安定の原因と特定し、それを制約。
- Fully Looped Transformer, arXiv:2605.18797。原因は勾配の振動と残差の爆発。
- Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping, arXiv:2606.29983。ループ数の確率的スケジュール。
- What Breaks Depth Extrapolation in Looped Language Models?（NeurIPS 2026）。損失の重み付けで外挿が回復。
- Looped Transformers with Source-Centered State Evolution, alphaXiv 2607.27656。入力注入を「強制項（forcing term）」として扱う。**駆動系の見方にかなり近い**。

**見つからなかったもの（新規性の候補）**
1. フロケ加熱・前熱化・MBL の言葉で、ループ型モデルを定量化した研究。
2. **P2**：学習時の総時間を固定したうえで、L*/L_train が 1/α に対して**指数的に**伸びるかどうかという定量予測。
3. **空間的無秩序（時間一定のチャネルごとのランダム場）と時間的無秩序の比較**。既存研究のノイズ注入はすべて時間方向。

### 実現可能性
高い。小型モデルと合成タスクで済み、M4で回せる規模。

### 新規性を主張するために必要な比較対象（設計に反映済み・一部追加予定）
- ループ数のランダム化学習（`train_loops: uniform`）← 実装済み
- 毎回のノイズ注入（`temporal_annealed`）← 実装済み。Geiping系の既存手法の代理
- 固定点への収束度（`cos_prev`）← 実装済み。L* の延びが単に「固定点に落ちただけ」かを判別する
- 外側の正規化、注入パラメータのスペクトルノルム制約（Parcae）← **未実装**。結果が良ければ追加する

### リスク
- 「α を小さくすると安定」は、固定点の安定性（線形化したヤコビアンのスペクトル半径）で既に説明できる可能性が高い。Parcae の線形解析がそれに当たる。指数的な伸び（P2）が出なければ、物理の枠組みに上乗せの価値はない。
- 空間的無秩序が効かなければ、MBL の類推は棄却。

## D-2 IPRによる局在モード特定 → 混合精度
### 判定：**一部既存**
- CMPQ, arXiv:2410.13056：活性化のL2ノルムでチャネルを選び、上位約0.45%をFP16。
- ResQ, arXiv:2412.14363：**分散の大きい低ランク部分空間を高精度**で保持し、残りを回転して量子化（＝共分散の固有ベクトルを使う点で本案に近い）。
- LLM.int8()、Atom：大きさの閾値で外れ値を分離。
- IPR を基準にしたものは見つからなかった。ただし差分は「選び方の指標（大きさ・分散 vs 局在度）」だけで、新規性は小さい。ResQ との直接比較が必須。

## そのほかの仮説
C-7, C-8, D-3, D-4, D-5, D-6, D-7, D-9, T-0, T-2, T-4 は **未調査**。

## 文献の書誌確認
- 確認済み：Geiping et al. 2025（arXiv:2502.05171, NeurIPS 2025）
- 未確認のまま：HANDOFF.md §6 の残り全部。前熱化については Abanin–De Roeck–Ho–Huveneers（2015–2017）と Mori–Kuwahara–Saito（PRL 2016）を教材で引用しているが、書誌の照合はしていない。
