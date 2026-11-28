# 共有環境での自律 Agent ライフサイクル契約（Phase 5）

本ドキュメントは、`doc\roadmap_ja.md` の Phase 5（共有環境での自律 Agent ライフサイクル）における具体的な I/O・所有権・継承・イベント契約を記録する。
Phase 0〜4 の単一個体・外部選択契約（`doc\MinimalOrganismContract_ja.md`）とは経路を分離し、既存の 18入力・8出力契約を壊さずに段階的に進める。

---

## P5-01: 個体内成長（`bud`）と子孫 Agent 生成（`reproduce`）の分離

**状態:** 承認済み（P5-01）  
**問い:** 同一の CPPN + Interpreter + 慣性物理 World の枠組みの中で、個体内の細胞増殖（`bud`）と genotype 継承を伴う別 Agent の種 Cell 生成（`reproduce`）を、Action・所有権・イベントログ上で曖昧さなく識別・再現できるか。  
**証拠レベル:** 機構確認および所有権分離・決定論的再現の検証（資源収支、死亡、自律生態、進化的適応の証拠ではない）。

### 既存経路との分離と I/O 契約

- **既存経路の保護:** `simulation\minimal_organism.py` の `MinimalOrganismWorld`（単一 Agent、18入力・8出力）は変更せず維持する。Phase 5 の共有環境・複数 Agent 経路は `simulation\shared_lifecycle.py` に独立定義する。
- **入力（18要素・既存再利用）:** `development_position` (2) + `state` (4) + 物理結合近傍の相対位置 (4×2) + mask (4)。物理結合は `bud` で張られた同 Agent 内の結合のみであり、別 Agent の知覚や資源入力は P5-02／P5-04 以降の契約とする。
- **出力（11要素の Raw Vector）:** `SharedLifecycleInterpreter` が以下の用途を割り当てる（`dict` 入力および非有限値・形状不一致は明示的エラーで拒否する）。

| 出力位置（0始まり） | Interpreter が割り当てる用途 | 備考 |
|---|---|---|
| 0–3 | 次 `state` | 4要素 |
| 4–6 | `bud`（個体内成長） | `[gate, dx, dy]`、`gate > 0.5` で発火 |
| 7 | `contraction` | `[-1, 1]` に clip |
| 8–10 | `reproduce`（子孫 Agent 生成） | `[gate, dx, dy]`、`gate > 0.5` で発火 |

**選定理由と退けた代替案:**
- `bud` と対称な `[gate, dx, dy]` の 11 出力を採用した。
- 代替案「9出力（`reproduce` は gate のみ1要素で方向を流用・固定）」は成長方向と放出方向が結合してしまうため採用しなかった。
- 代替案「既存8出力を維持し値帯や Profile で分岐」は既存経路の I/O と混在し、`bud` と `reproduce` の独立した識別・比較が曖昧になるため採用しなかった。

### 所有権・継承・再発生の区別

| 観点 | `bud`（個体内成長） | `reproduce`（子孫 Agent 生成） |
|---|---|---|
| 所属 Agent | 親 Cell と同一の `agent_id` | 新規 `LifecycleAgent`（`agent-000001` 等の決定論的 ID、`parent_agent_id`、`generation = parent.generation + 1`） |
| Genome / Interpreter | 親 Agent のインスタンスを共有 | `genome = parent.genome.copy()`（P5-01 は無変異の独立インスタンス）、`interpreter` も同一規則の独立インスタンスを生成 |
| Profile と継承規則 | 誕生時に `agent.birth_profile` で固定 | `birth_profile` と `profile_one_contraction_slot` の規則を子 Agent へ継承。子孫の種 Cell 自体は `profile = 0`（誕生時固定）で開始 |
| 種 Cell / 発生座標 | `is_seed = False`、`development_position = parent.development_position + offset` | `is_seed = True`、`development_position = (0.0, 0.0)` |
| State・年齢・速度 | `state = 0`、`age = 0`、`velocity = parent.velocity` | `state = 0`、`age = 0`、`velocity = parent.velocity` |
| 物理 bond | 親 Cell と `PhysicalBond(parent.id, child.id)` を張る（親の結合数上限 4：`degree_limit`） | **親 Cell と物理 bond を張らない**（そのため `degree_limit` を課さない） |

**P5-01 での無変異コピー方針（理由と代替案）:**
- P5-01 ではまず `genome.copy()` による無変異の独立コピーのみを実装し、所有権分離・独立再発生・イベント識別を確実に検証する。
- 代替案「P5-01 から `MutationConfig` オプションも同時に接続する」は、所有権・イベント分離の検証に乱数・変異設定の論点を混ぜるため、後続タスク（P5-05 準備時等）へ分離した。

### 実行主体（全 Cell 許可）と将来の制約・懸念

- **実行主体:** `reproduce` は Agent 単位のトップダウン命令ではなく、物理空間上の各 Cell が局所入力と自身のエネルギー・位置から発行する Action とする。P5-01 では全 Cell に `reproduce` を許可する（全能性の一時的な最小表現）。
- **理由:** 「各 Cell が局所評価で行動し、個体性は相互作用と制約から生じる」コア設計契約と整合させるため。また、将来 Profile ごとの Interpreter 写像で生殖細胞（germline）と体細胞（soma）の分化を比較する余地を残すため。
- **未解決の懸念・再検討条件（P5-02／P5-05 へ引継ぎ）:**
  - P5-01 段階では資源・代謝コストがないため、複数 Cell が同時に子孫を放出できる不自然さが残る。これは P5-02 の資源収支とコスト設計で抑制を検討する。
  - 一方で、生殖コストや条件のハードルを上げすぎると、再生産できる Cell 構成が初期に簡単に失われて即絶滅し、進化シミュレーションとして成り立たない懸念がある。P5-02 のコスト設定および P5-05 の有限生態実験で、即絶滅と単細胞即時分裂の双方を含めて実測・調整し、必要なら生殖可能条件や Profile 分化の設計を再検討する。

### タイミング・競合・暫定コスト・イベント形式

- **予約と確定の順序:** `bud` と `reproduce` はいずれも制御区間内の Action 適用フェーズで予約し、物理ステップ後の区間末に予約順（Cell の `birth_order` 昇順、同一 Cell 内は `bud` → `reproduce` の固定順）で重なり判定（許容重なり 5%、`overlap > 0.05 + 1e-9` で `birth_overlap` 拒否）を経て確定する。
- **暫定コストと区間末再確認（P5-02 までの暫定）:** 既存 `bud` と同じ「無償付与なし・コスト 1 を控除し残りを親と子で等分（`parent.energy < 1` は `energy_limit` 拒否）」を両 Action に適用する。同一 Cell が同区間で `bud` と `reproduce` を両方予約した場合、先の確定で親エネルギーが 1 未満になれば後続は区間末で `energy_limit` 拒否（`spent_cost = 0`）とする。
- **安全上限:** 総 Cell 数上限は既定 64（`cell_limit`）、制御区間上限は 1,000。実時間 `deadline` は運用上の安全保護のみとし、結果判定に使わない。
- **イベント識別:**
  - 個体内成長: `event: "bud"`（`status`: `"reserved" | "born" | "rejected" | "unexecuted"`、`agent_id`, `parent_cell_id`, `child_cell_id`, `offset`, `spent_cost` 等）
  - 子孫 Agent 生成: `event: "agent_birth"`（`status`: `"reserved" | "born" | "rejected" | "unexecuted"`、`parent_agent_id`, `child_agent_id`, `generation`, `parent_cell_id`, `child_cell_id`, `offset`, `spent_cost` 等）
  - `snapshot()` に `agents` 一覧（`id`, `agent_order`, `parent_agent_id`, `generation`, `birth_profile`, `profile_one_contraction_slot`, `cell_ids`）および各 Cell の `is_seed` を記録する。

### 対象外（後続タスクへ残す項目）

- 有限・再生可能な資源と代謝・生殖コスト収支（P5-02）
- Cell 死亡、Agent 消滅、bond／membership cleanup（P5-03）
- 身体境界と子孫の物理分離・接触・通信の一般規則（P5-04）
- 生殖時変異と外部順位選択なしの有限生態実験（P5-05）

### 実装と検証結果（P5-01）

- **実装:** `simulation\shared_lifecycle.py`（`SharedLifecycleInterpreter`, `LifecycleAgent`, `SharedLifecycleWorld`）
- **テスト:** `tests\test_shared_lifecycle.py`（13件の決定論的テスト: 11要素 I/O 検証、`bud` 単独、`reproduce` 単独、同時発火の順序・重なり・区間末エネルギー不足、`degree_limit` との切り分け、非種 Cell からの生殖リセット・継承した `profile_one_contraction_slot` の独立動作、cross-agent の 18入力分離、`LifecycleAgent` 検証と帰属不一致検出、失敗時の `unexecuted` 記録、独立2 World の再現性）
- **確認コマンド:** `$env:MPLBACKEND='Agg'; python -m pytest tests -q`（664 passed、既存 `MinimalOrganismWorld` を含む全スイートで回帰なし）
- **限界:** 上記テストは手組の診断用 CPPN による機構確認・所有権分離の検証であり、資源制約下の再生産維持や進化の証拠ではない。

