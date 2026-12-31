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
- **安全上限:** 総 Cell 数上限は既定 64（`cell_limit`）、制御区間上限は既定 1,000（opt-in の `max_control_intervals` で正整数を指定して拡張可能；観察予算は実行メタデータであり `snapshot()` には含めず、既定値 1,000 と異なる場合のみ実験ランナーの `metadata.json` に記録する）。実時間 `deadline` は運用上の安全保護のみとし、結果判定に使わない。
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

---

## P5-02: 有限・再生可能な資源グリッドとコスト収支

**状態:** 承認済み（P5-02）  
**問い:** 共有環境上の 2D 有限再生資源グリッドと、摂取・維持・収縮 Action・`bud`・`reproduce` の各コストを導入したとき、環境側と Cell 側の全エネルギー収支（未払い不足を含む）を毎区間・累計で誤差なく追跡・再現できるか。  
**証拠レベル:** 機構確認および収支保存・決定論的再現の検証（死亡処理・自律生態・進化・自発移動の証拠ではない）。

### 既存経路との互換と I/O 契約

- **I/O 維持:** 18入力・11出力の CPPN I/O 契約は変更しない。資源摂取は受動摂取とし、エネルギー残量や資源量の CPPN 入力化は P5-02 の対象外とする。
- **P5-01 互換:** `SharedLifecycleWorld` で `resource_config=None`・`cost_config=None`・`energy_max=None` を省略した既定設定は P5-01 と同一挙動（資源なし、維持費 0、収縮コスト 0、`bud` / `reproduce` コスト 1、上限＝初期エネルギー）を維持する。
- **選定理由と退けた代替案:**
  - **2D 均質資源グリッドを採用:** 現在の等方粘性物理では自発的な長距離移動が未確認であるため、離散餌パッチ探索を前提にせず、移動なしでも現在マスから摂取でき、かつ `bud` / `reproduce` の広がりが局所密度競争に効く 2D 均質グリッドを採用した。
  - **単一グローバルプールを退けた理由:** 実装は最も単純だが、空間的な偏りや成長・配置の広がりが資源獲得に効く余地がない。
  - **20入力化（エネルギー・資源の入力追加）を退けた理由:** P5-02 は収支追跡の土台整備に集中し、P5-01 との I/O 互換性を保つため。

### 有限 2D 資源グリッド（`ResourceGridConfig` / `ResourceGrid`）

- **設定:** `width >= 1`, `height >= 1`, `cell_size > 0`, `capacity >= 0`, `regen_per_interval >= 0`, `max_intake_per_cell >= 0`, `initial_fill ∈ [0, 1]`（既定 `1.0`）。不正値・非有限値は明示的に拒否する。
- **座標対応:** 原点 `(0.0, 0.0)` が中心になるよう `origin_x = -0.5 * width * cell_size`, `origin_y = -0.5 * height * cell_size` とし、`ix = floor((x - origin_x) / cell_size)`, `iy = floor((y - origin_y) / cell_size)` でタイルを決定する。グリッド範囲外の Cell の摂取量は `0` とする。
- **順序不変な受動摂取:** 各既存 Cell の要求量を $d_i = \min(\text{max\_intake\_per\_cell}, \max(0, \text{energy\_max} - \text{energy}_i))$ とする。同一タイル内の残資源 $R$ が $\sum d_i$ 以上なら満額、不足時は $d_i \cdot (R / \sum d_i)$ で按分し、`birth_order` による早い者勝ちを避ける（浮動小数点加算順を固定するためタイル内の合算は決定論順で行う）。

### コスト設定（`EnergyCostConfig`）と更新順序

- **設定:** `maintenance_cost >= 0`, `contraction_cost_rate >= 0`, `bud_cost >= 0`, `reproduce_cost >= 0`, `reproduce_min_energy`（省略時は `reproduce_cost`、指定時は `reproduce_min_energy >= reproduce_cost` を要求）。
- **1制御区間の更新順:**
  1. **Control:** `sense` / `act` / `commit` と `bud` / `reproduce` 予約。予約時は「当区間の最大可能摂取量を加え維持コストを差し引いても必要エネルギーに届かない場合」に早期 `energy_limit` 拒否、既に `len(cells) >= max_cells` のときに早期 `cell_limit` 拒否を行う（残り枠の最終 `cell_limit` 判定は確定順に行い、到達不能な先行予約が後続の合法な spawn の枠を占有しない）。
  2. **Physics:** `applied_contraction` を確定し物理サブステップを実行（`drive_off=True` 時は `applied_contraction = 0`）。
  3. **Intake:** 既存 Cell のみが資源グリッドから受動摂取する。
  4. **Metabolism（Maintenance & Action cost）:** 既存 Cell のみから `maintenance_cost`、次いで `contraction_cost_rate * |applied_contraction|` を徴収する。エネルギーは `0.0` で下限クリップし、払えなかった分は `maintenance_shortfall` / `action_shortfall` として明示記録する（死亡削除は P5-03）。
  5. **Spawn finalization:** 予約順に `bud`（必要エネルギー `bud_cost`）と `reproduce`（必要エネルギー `reproduce_min_energy`、消費コスト `reproduce_cost`）を確定し、コスト控除後の残余を親と子で等分する。新誕生 Cell は当区間の摂取・維持・Action コストを払わない。
  6. **Regeneration:** 全タイルへ `+regen_per_interval` を加算し `capacity` で頭打ちする。

### 収支保存則と記録

毎制御区間（`balance_history` / `last_interval_balance`）および累計（`cumulative_balance`）について、以下を数値誤差内で検証可能にする。

- **環境収支:** $\text{resource\_after} - \text{resource\_before} = \text{regenerated} - \text{intake}$
- **Cell 群収支:** $\text{cell\_energy\_after} - \text{cell\_energy\_before} = \text{intake} - \text{maintenance\_paid} - \text{action\_paid} - \text{bud\_cost\_paid} - \text{reproduce\_cost\_paid}$
- `cumulative_balance` は初期付与 `initial_energy` と累計 `intake` を分離して記録し、P5-05 で「初期エネルギー消費後の再生産」を判定できる土台とする。
- 区間途中で `PhysicsFailure` や `TimeoutError` が発生した場合、`balance_history` には完了した区間のみを記録し、`cumulative_balance`（および `failure["state"]["cumulative_balance"]`）は確定済みフェーズ分まで反映してライブ残量との保存則を維持する。

### 対象外（後続タスクへ残す項目）

- エネルギー 0 到達時の Cell 死亡、Agent 消滅、bond／membership cleanup（P5-03）
- 身体境界と子孫の物理分離・接触・通信の一般規則（P5-04）
- 生殖時変異と外部順位選択なしの有限生態実験（P5-05）

### 実装と検証結果（P5-02）

- **実装:** `simulation\shared_lifecycle.py`（`ResourceGridConfig`, `ResourceGrid`, `EnergyCostConfig`、`SharedLifecycleWorld` の `intake` → `metabolism` → `spawn` → `regeneration` フェーズ、区間・累計の収支台帳および `snapshot()` 出力）
- **テスト:** `tests\test_shared_lifecycle.py`（P5-02 分 9 件追加、計 22 件の決定論的テスト: 設定検証、`drive_off` 対照での維持・収縮コスト差、初期エネルギー超過後の資源摂取による生殖成立と `reproduce_cost` / `reproduce_min_energy`、エネルギー 0 到達時の `shortfall` 明示記録、同一タイル按分と隣接タイル広がりおよび順序不変性、枯渇タイル上の先行予約が `max_cells` 残り枠を阻害しないこと、spawn 途中失敗時の `balance_history` / `cumulative_balance` 保存則、範囲外摂取 0・P5-01 既定互換・丸め上振れ境界、独立 2 World の再現性）
- **確認コマンド:** `$env:MPLBACKEND='Agg'; python -m pytest tests -q`（673 passed、回帰なし）
- **限界:** 上記テストは手組の診断用 CPPN による収支保存・機構確認であり、死亡処理や自律生態・進化の証拠ではない。

---

## P5-03: Agent membership と death cleanup の一貫化

**状態:** 承認済み（P5-03）  
**問い:** Cell の死亡（餓死・寿命）、一部 Cell 死亡時の bond／未実行予約／参照の後始末、全 Cell 喪失時の Agent 消滅と子孫 Agent の独立存続、および絶滅状態を、物理・イベントログ・収支台帳・系統集計の間で矛盾なく決定論的に維持できるか。  
**証拠レベル:** 機構確認および所有権・物理・収支・集計の一貫性検証（進化や生態維持の証拠ではない）。

### 既存互換と `DeathConfig`

- **既存互換:** `SharedLifecycleWorld(..., death_config=None)`（既定 `None`）は死亡なしとし、P5-01 / P5-02 の既存テストと完全互換を維持する。
- **`DeathConfig`:** `kill_at_zero_energy: bool = True`、`max_age: int | None = None`（指定時は正の整数 `>= 1`、`cell.age >= max_age` で寿命死）。`kill_at_zero_energy=False` かつ `max_age is None` は無効な設定として明示的に拒否する（死亡無効は `death_config=None` を使う）。
- **選定理由と退けた代替案:**
  - `energy <= 0`（餓死）を基本としつつ、静的な省エネ占有との比較・世代交代条件のために任意の `max_age` を opt-in 可能とした。
  - 残余エネルギーは死骸還流せず `death_energy_lost` として散逸計上する（死骸からの物質循環は `doc\roadmap_ja.md` の長期ブランチ対象）。
  - 一部 Cell 死亡時は死亡 Cell とその接続 bond・未実行予約・参照のみ除去し、残存 Cell は bond が分断されても同一 Agent のまま存続する（非連結断片の連鎖消滅や勝手な別 Agent 化は P5-04 の身体境界論点および種 Cell 再発生契約に反するため採用しなかった）。

### 1制御区間の更新順と Death & Cleanup 規則

更新順を `Control` → `Physics` → `Intake` → `Metabolism` → **`Death & Cleanup`** → `Spawn finalization` → `Regeneration` とする。

- **死亡判定（`birth_order` 昇順）:** `kill_at_zero_energy` 有効かつ `cell.energy <= 0.0` なら `"energy_depleted"`、`max_age is not None` かつ `cell.age >= max_age` なら `"max_age"`。両方同時なら主因 `reason="energy_depleted"`、併記 `reasons=["energy_depleted", "max_age"]`。
- **予約キャンセル:** 死亡 Cell を親とする未実行 `pending_spawns` は `status="rejected", reason="parent_dead", spent_cost=0.0` としてイベント記録し、予約キューから除外する。
- **物理・参照・帰属 cleanup:**
  - 死亡 Cell を含む全 `PhysicalBond` を除去して `InertialPhysicsSolver` を再構築する（dangling bond を残さない）。
  - 生存 Cell の `conn_out` から死亡 Cell ID を除去し、死亡 Cell 自身の `conn_out` も空化する。`_applied_commands` から死亡 Cell ID を削除する。
  - `self.cells` と所属 `agent.cells` から除去する。
  - 死亡 Cell の残余エネルギーを `death_energy_lost` へ計上する（区間・累計とも即時更新）。
  - `event: "cell_death"` を記録する（`agent_id`, `cell_id`, `is_seed`, `age`, `energy_lost`, `reason`, `reasons`, `control_interval`, `time`）。
- **Agent 消滅と系統履歴（`agent_order` 昇順）:**
  - 所属 Cell が 0 になった Agent を active な `self.agents` から除去し、`event: "agent_death"`（`agent_id`, `parent_agent_id`, `generation`, `control_interval`, `death_control_interval`, `time`, `last_cell_id`）を記録する。
  - 誕生・消滅を含む全 Agent の系統情報は `agent_lineage` に保持し、子孫 Agent は親 Agent の消滅に影響されず独立存続する。`birth_control_interval` は誕生イベントが発生した制御区間番号（初期 root Agent は `0`、区間 `k` 末の `agent_birth` で誕生した子孫は `k` で区間 `k+1` から活動）を記録する。
  - `_validate_state()` は active な `self.agents` に空の Agent が残っていないこと、`self.agents` と `agent_lineage` の `alive=True` 集合が一致すること、および dangling な `PhysicalBond` / `conn_out` がないことを検査する。
  - `max_cells` 満杯時の早期 `cell_limit` 拒否は Control 時点の `len(cells)` 基準であり、同一区間の Death フェーズで空いた枠は次区間から利用できる。
- **絶滅（`extinct`）の扱い:** 全 Cell 喪失（`len(self.cells) == 0`）はエラー（`failed=True`）ではなく正常な生態結果（`extinct=True`）とし、後続 `step()` でも資源再生・収支記録・`snapshot()` が継続できる。

### 収支保存則の更新

- **環境収支:** $\text{resource\_after} - \text{resource\_before} = \text{regenerated} - \text{intake}$（不変）
- **Cell 群収支:** $\text{cell\_energy\_after} - \text{cell\_energy\_before} = \text{intake} - \text{maintenance\_paid} - \text{action\_paid} - \text{bud\_cost\_paid} - \text{reproduce\_cost\_paid} - \text{death\_energy\_lost}$

### 対象外（後続タスクへ残す項目）

- 身体境界と子孫の物理分離・接触・通信の一般規則（P5-04）
- 死骸からの物質循環（長期ブランチ）
- 生殖時変異と外部順位選択なしの有限生態実験（P5-05）

### 実装と検証結果（P5-03）

- **実装:** `simulation\shared_lifecycle.py`（`DeathConfig`、`SharedLifecycleWorld` の `death` フェーズ・未実行予約キャンセル・bond／`conn_out`／`_applied_commands`／`agents` cleanup・`agent_lineage` 保持・`extinct` 継続・`death_energy_lost` 台帳計上・`_validate_state()` の空 Agent／lineage 不整合／dangling `conn_out` 検証）
- **テスト:** `tests\test_shared_lifecycle.py`（P5-03 分 8 件追加、計 30 件の決定論的テスト: `DeathConfig` 検証、餓死＋予約 `parent_dead` 拒否＋絶滅後の資源再生継続、V 字多細胞の中央死亡による bond 分断と残存 Agent 維持、親 Agent 死亡後の子孫独立存続と `agent_death`／`parent_dead`、独立 2 World 再現性と空幽霊 Agent 検出、餓死＋`max_age` 同時発生と `max_age` 単独モード、3 Cell 直鎖の端死亡での生存 bond／`conn_out` 保持と dangling `conn_out`／lineage 不整合検出、同区間内死亡直後の spawn 失敗での収支保存と複数 Cell／複数 Agent 同時死亡順）
- **確認コマンド:** `$env:MPLBACKEND='Agg'; python -m pytest tests -q`（681 passed、回帰なし）
- **限界:** 上記テストは手組の診断用 CPPN による死亡・cleanup・所有権整合性の機構確認であり、身体境界の一般規則（P5-04）や自律生態実験（P5-05）の証拠ではない。

---

## P5-04: 身体境界と子孫の物理的分離規則

**状態:** 承認済み（P5-04）  
**問い:** 共有環境での `bud` / `reproduce` 前後において、**ownership（所属）**・**bond（物理結合）**・**message（`conn_out`）**・**接触と物理分離（配置距離・運動量保存速度・反発）** の 4 境界を曖昧さなく強制・再現できるか。  
**証拠レベル:** 機構確認および境界不変条件・運動量保存・物理分離の決定論的検証（生態継続や進化の証拠ではない）。

### 既存互換と 4 境界の契約

- **既存互換:** `SharedLifecycleWorld(..., separation_config=None)`（既定 `None` → `SeparationConfig(distance=1.0, speed=0.0)`）は P5-01〜P5-03 の既存挙動と完全互換を維持する。CPPN I/O（18入力・11出力）は変更しない。
- **① ownership（所属）:**
  - `bud` は親と同一 Agent、`reproduce` は新規子孫 Agent に所属する。
  - Cell の `agent_id` は誕生時に固定し、誕生後の再代入・他 Agent への移籍・合併を禁止する（再代入は `AttributeError`）。
  - 一部 Cell 死亡で物理結合グラフが分断されても、残存 Cell は同一 Agent のまま存続する（P5-03 契約と一貫）。
- **② bond（物理結合）:**
  - `bud` のみ親 Cell と `PhysicalBond` を張る（結合上限 4）。`reproduce` は親および他 Agent との bond を一切張らない。
  - 全 `PhysicalBond` は同一 Agent 内に閉じ、dangling または cross-agent の bond は `_validate_state()` で拒否する。
  - 18 入力の物理近傍スロットは同 Agent 内の `PhysicalBond` 相手のみを参照し、別 Agent は含まれない。
- **③ message（`conn_out` / 通信）:**
  - Phase 5（`SharedLifecycleWorld`）では `message_router=None`（通信無効）とする。
  - `bud` / `reproduce` ともに親の `conn_out` を子へ自動コピー・自動接続しない（新生 Cell の `conn_out` は常に空）。
  - `conn_out` 参照は同一 Agent 内のみ許可し、dangling または cross-agent の `conn_out` は `_validate_state()` で明示拒否する（将来、別 Agent 間通信を扱う場合は Field や接触通信として別契約にする）。
- **④ 接触と子孫の物理的分離（`SeparationConfig`）:**
  - `SeparationConfig(distance: float = 1.0, speed: float = 0.0)`: `distance >= 1.0`（2 Cell の接触距離 `2 * radius = 1.0` 以上・有限実数）、`speed >= 0.0`（親と子孫種 Cell の相対分離速度 $\Delta v$・有限実数）。不正値・非有限値・`bool` は明示拒否する。
  - `SeparationConfig` は `reproduce` のみに適用し、`bud` には適用しない（`bud` は常に距離 `1.0`・親と同速度・bond あり）。
  - `reproduce` 確定時の配置と速度:
    - 配置位置: $\mathbf{p}_{\text{child}} = \mathbf{p}_{\text{parent}} + d_{\text{sep}} \hat{\mathbf{u}}$（$\hat{\mathbf{u}}$ は予約済み単位方向ベクトル）。親以外の全 Cell（同 Agent / 別 Agent を問わず）に対して許容重なり 5%（`overlap > 0.05 + 1e-9` で `birth_overlap` 拒否）を適用する。
    - 速度（等質量 `mass=1` の運動量保存）: $\mathbf{v}_{\text{child}} = \mathbf{v}_{\text{parent,before}} + \frac{1}{2} v_{\text{sep}} \hat{\mathbf{u}}$、$\mathbf{v}_{\text{parent,after}} = \mathbf{v}_{\text{parent,before}} - \frac{1}{2} v_{\text{sep}} \hat{\mathbf{u}}$。
    - 親の速度更新を含めた候補状態で `physics_solver.inspect(candidates)` を検証してから確定し、`PhysicsFailure`（`speed_limit` / `distance_limit` 等）時は親の速度も元の値へロールバックする。
  - 接触反発: 同 Agent / 別 Agent を問わず全 Cell ペアに同一の `compute_repulsion_forces` と `max_overlap` 監視を適用する。別 Agent との接触は物理反発のみであり、ownership・bond・`conn_out`・18 入力へ混入しない。
  - 記録: `agent_birth`（`born`）イベントに `spawn_offset`, `separation_distance`, `separation_speed`, `parent_velocity` を記録し、`snapshot()` に `separation` 設定を記録する。

**選定理由と退けた代替案:**
- **設定可能な距離＋運動量保存速度を採用:** 距離 `1.0`・速度 `0` のままでは bond のない親子が張り付き続けて互いに `birth_overlap` で阻害し合う一方、片側だけに初速度を与えると運動量保存が崩れるため、既定互換を保ちつつ `SeparationConfig` で距離と運動量保存キックを指定可能とした。
- **`conn_out` を同 Agent 内限定で cross-agent 拒否とした理由:** `bud` と `reproduce` の身体境界を bond・ownership と揃えて明確にし、P5-03 の同 Agent 内 `conn_out` cleanup テストとも整合させるため。

### 対象外（後続タスクへ残す項目）

- 生殖時変異と外部順位選択なしの有限生態実験（P5-05）
- 別 Agent 間の通信・Field 知覚・能動移動の確立、および物質循環（長期ブランチ）

### 実装と検証結果（P5-04）

- **実装:** `simulation\shared_lifecycle.py`（`SeparationConfig`、`_LifecycleCell.agent_id` の誕生時固定、`reproduce` での分離距離・等質量運動量保存キックと `inspect()` 失敗時の親速度ロールバック・`_candidate_ids` 保全、`birth_overlap` 拒否時の `spawn_offset` / `separation_distance` 記録、`_validate_state()` の `message_router` 無効強制および cross-agent `conn_out` 拒否、`snapshot()` の `separation` 記録）
- **テスト:** `tests\test_shared_lifecycle.py`（P5-04 分 8 件追加、計 38 件の決定論的テスト: `SeparationConfig` 異常値拒否、`agent_id` 不変制約と `bud`/`reproduce` での `conn_out` 非コピーおよび cross-agent `conn_out` 拒否、既定 vs 分離設定の距離・運動量保存・時間経過での離間と `bud` 非影響、`speed_limit` 超過時の親速度ロールバック（対称・非ゼロ親速度の親側単独超過）と `failure["physics_state_ids"]` 整合、`message_router`・cross-agent bond・dangling bond 拒否、別 Agent 相手 `birth_overlap` 拒否時の親速度不変と `spawn_offset` ログ、別 Agent 接触の物理反発のみ作用（18 入力・bond・`conn_out`・ownership 非混入）、独立 2 World 再現性）
- **確認コマンド:** `$env:MPLBACKEND='Agg'; python -m pytest tests -q`（689 passed、回帰なし）
- **限界:** 上記テストは手組の診断用 CPPN による身体境界・分離機構の決定論的確認であり、生殖時変異を伴う自律生態・複数世代継続（P5-05）の証拠ではない。

---

## P5-05: 外部順位選択なしの有限生態実験

**状態:** 承認済み・実行済み（P5-05）  
**問い:** 外部 evaluator による親選択を外した共有の有限再生環境において、Agent の birth/death・資源収支・密度・系統を記録し、初期エネルギー消費後も複数世代の再生産が成立するか、また「資源再生の有無」「有限寿命 `max_age` の有無」「固定構造パラメータ変異の有無」で個体数・世代・絶滅・静的占有・遺伝子型変化にどのような差が生じるか。  
**証拠レベル:** 有限生態系での機構・収支・複数世代継続および条件比較の観察（ランダム初期個体からの生殖能力獲得、多細胞化、累積進化、多様性維持、OEE の証拠ではない）。

### 追加した生殖時変異契約（`mutation_config`）

- **既存互換:** `SharedLifecycleWorld(..., mutation_config: MutationConfig | None = None)`（既定 `None` で P5-01〜P5-04 と完全互換）。
- **決定論的 RNG 導出と所有権:** `mutation_config` 指定時の `reproduce` では、`SeedSequence([self.seed, 0x4D555441, child_agent_order])`（`PCG64`）から独立した RNG を導出し、`parent_agent.genome.mutate(mutation_config, rng)` で子孫専用の新規 `CPPNGenome` を生成する。親の `genome` や同 Agent 内 `bud` には一切漏れない。
- **記録:** `agent_birth`（`born`）イベントおよび `agent_lineage` に `genome_hash`（SHA-256）、`mutation_count`、`mutations` を記録する。

### 実験条件・対照・予算（`experiments\shared_lifecycle\ecology.py`）

- **共有環境（全条件共通、外部順位選択なし）:**
  - 資源グリッド: `9×9`, `cell_size=1.0`, `capacity=4.0`（総容量 `324.0`）, `max_intake_per_cell=1.5`, `initial_fill=1.0`, 再生条件 `regen_per_interval=0.5`（枯渇対照 `0.0`）
  - コスト: `maintenance_cost=0.4`, `contraction_cost_rate=0.2`, `bud_cost=1.0`, `reproduce_cost=2.0`, `reproduce_min_energy=4.0`
  - 初期エネルギー: `initial_energy=6.0`, `energy_max=8.0`、物理分離: `SeparationConfig(distance=1.5, speed=0.8)`、安全上限: `max_cells=64`
  - 予算: 各 run `200` 制御区間（2,000 物理ステップ）、実時間 `timeout_seconds=120.0`（運用上の安全保護のみ）
  - 変異条件: `MutationConfig(weight_probability=0.2, bias_probability=0.2, activation_probability=0.05, weight_std=0.1, bias_std=0.1)`
- **初期個体（手組 Founder とランダム初期診断を分離）:**
  - **本実験 Founder（手組の診断用 18→11 最小生殖個体 `minimal_reproducer_genome()`）:** `state[0..1]` の 2D 振動で `reproduce` 方向が回転し、エネルギー条件を満たすと子孫を放出する手組 CPPN（`bud_gate=0.0` で初期は単細胞、`bud` 用結合は変異可能）。
  - **ランダム初期診断（`random_lifecycle_genome(seed)`）:** Phase 2 同系統の 18→8→11 ランダム CPPN（5 seed: `0..4`）を再生あり・`max_age=40`・変異あり環境へ単独投入。

### 実行結果と観察（`outputs\p5_05_finite_ecology_20261206_v2`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.ecology --out-dir outputs\p5_05_finite_ecology_20261206_v2 --control-steps 200 --timeout-seconds 120`
- **技術的検証:** 全 14 run が `status=completed`（物理発散・タイムアウト 0 件）、本実験 9 run 全件で独立再実行が完全一致（`all_replays_matched=True`）、収支保存誤差は全 run で資源 $\le 4.9 \times 10^{-13}$（最大 `4.83e-13`）・Cell エネルギー $\le 1.7 \times 10^{-12}$（最大 `1.66e-12`）。

| 条件 | seed | 結果 | 絶滅区間 | `agent_birth` | `agent_death` | `bud` | 最大世代 | 初期E超 `birth`（gen2+） | 最終生存 Agent | 累計摂取 | 累計再生 | ユニーク遺伝子型（総/最終） |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `regen_starve_clone` | 0 | 生存 | — | 55 | 41 | 0 | 5 | 54 (53) | 15 | 1167.0 | 1142.5 | 1 / 1 |
| `regen_starve_mutate` | 0 | 生存 | — | 51 | 36 | 0 | 5 | 50 (49) | 16 | 1154.8 | 1133.0 | 51 / 15 |
| `regen_starve_mutate` | 1 | 生存 | — | 38 | 26 | 0 | 5 | 37 (36) | 13 | 994.6 | 976.4 | 39 / 13 |
| `regen_starve_mutate` | 2 | 生存 | — | 32 | 21 | 0 | 5 | 31 (30) | 12 | 883.0 | 869.0 | 33 / 12 |
| `regen_aged_clone` | 0 | 絶滅 | 102 | 19 | 20 | 0 | 5 | 18 (17) | 0 | 279.8 | 279.8 | 1 / 0 |
| `regen_aged_mutate` | 0 | 生存 | — | 122 | 98 | 0 | 16 | 121 (120) | 25 | 1504.4 | 1427.6 | 122 / 25 |
| `regen_aged_mutate` | 1 | 絶滅 | 60 | 16 | 17 | 0 | 4 | 15 (14) | 0 | 233.8 | 233.8 | 17 / 0 |
| `regen_aged_mutate` | 2 | 絶滅 | 105 | 19 | 20 | 0 | 5 | 18 (17) | 0 | 237.3 | 237.3 | 20 / 0 |
| `no_regen_control` | 0 | 絶滅 | 18 | 3 | 4 | 0 | 3 | 2 (2) | 0 | 16.0 | 0.0 | 1 / 0 |
| `random_diagnostic` | 0–4 | 全5件絶滅 | 39 | 0 | 1 | 0 | 0 | 0 (0) | 0 | 17.7–20.1 | 17.7–20.1 | 1 / 0 |

- **観察（事実）:**
  - **枯渇対照との差:** 資源再生なし（`no_regen_control`）は区間 18 で絶滅したのに対し、資源再生ありの生存 run では初期エネルギー `6.0` を大きく上回る累計摂取（`883.0〜1504.4`）と初期エネルギー超過（累計摂取・累計消費ともに `> 6.0`）後の世代 2 以上 `agent_birth`（`30〜120` 件）が発生した。
  - **餓死のみ条件（`max_age=None`）:** 無変異・変異ありとも全 4 run が 200 区間生存したが、全件で `max_gen=5` に留まり、初期世代を含む個体がタイルを占拠し続ける半・静的占有が観察された。
  - **有限寿命条件（`max_age=40`）:** 無変異（`regen_aged_clone`）は区間 102 で絶滅し、変異ありでも 3 seed 中 2 seed（s1, s2）は区間 60・105 で絶滅した。一方 s0 は区間 54–58 および 74–77 の 2 個体ボトルネックを経てグリッド全域へ広がり、200 区間時点で 25 Agent（うちグリッド外 3 Cell）・最大世代 16・累積 `agent_birth=122`・`agent_death=98` へ到達した。
  - **ランダム初期診断（5 seed）:** 全 5 seed で `agent_birth=0`・`bud=0` のまま、維持費と摂取が均衡して `max_age=40`（区間 39）で寿命死した。
  - **形態面の観察:** 全 14 run で `bud=0` であり、200 区間内に多細胞化は生じず単細胞系統のままであった。
- **成果物:** `outputs\p5_05_finite_ecology_20261206_v2\summary.json`、各 run ディレクトリの `metrics.csv` / `metrics.npz` / `events.json` / `lineage.json` / `metadata.json` / `final_snapshot.json`、可視化 `ecology_comparison.png`（本実験全 seed 描画） / `final_spatial_snapshots.png`（グリッド境界と `off_grid` 明示）。
- **限界:**
  - 本実験の複数世代継続は手組の最小生殖 Founder からの結果であり、ランダム初期個体からの生殖能力の自発的獲得は未達成（5/5 絶滅）。
  - `max_age=40`＋変異ありでも 3 seed 中 2 seed は絶滅しており、1 seed（s0）の 16 世代到達は安定した進化的適応や多様性維持の保証ではない。
  - 全 run で単細胞（`bud=0`）のままであり、多細胞身体の有用性・形態多様性・環境改変・OEE の検証は今後の課題である。
- **テストと確認コマンド:** `tests\test_shared_lifecycle.py`（`mutation_config` 検証・独立ストリーム・`activation` 変異・失敗ロールバック 2 件追加、計 40 件）および `tests\test_shared_lifecycle_ecology.py`（Founder 検証・単一 run 収支/replay・スイート実行/上書き防止・タイムアウト時の `failure.json` 保存と CLI 非ゼロ終了 4 件）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest tests -q` → **695 passed**（回帰なし）。

---

## 長期ブランチ初回診断: 結合介在エネルギー輸送と不均一有限資源での多細胞比較

**状態:** 承認済み・実行済み（Phase 5 ゲート完了後、`bud=0` ボトルネック診断）  
**問い:** 共有の有限再生環境において、同 Agent 内の `PhysicalBond` を介した保存的エネルギー輸送（拡散）と空間不均一な有限資源（富栄養／貧栄養の市松グリッド）を導入したとき、`bud` で結合多細胞体を作る Founder は、単細胞 Founder および輸送なし対照と比べて、生存・資源摂取・身体維持・初期エネルギー超過後の子孫 Agent 世代数に再現可能な差を生じるか。  
**証拠レベル:** 共有環境での機構確認および手組 Founder 間の生態対照比較（単細胞やランダム初期個体からの自発的多細胞化進化、形態多様性維持、OEE の証拠ではない）。

### 追加した世界法則契約（opt-in・P5-01〜P5-05 完全互換）

- **既存互換:** `SharedLifecycleWorld(..., bond_energy_transfer_rate=0.0)` および `ResourceGridConfig(..., regen_map=None)` が既定であり、P5-01〜P5-05 の挙動を一切変更しない。18 入力・11 出力の CPPN I/O 契約、4 境界（ownership / bond / `conn_out` / 分離）も維持する。
- **同 Agent 内 `PhysicalBond` エネルギー輸送（`bond_energy_transfer_rate ∈ [0.0, 0.25]`）:**
  - 更新順を `Control` → `Physics` → `Intake` → **`Bond Transfer`** → `Metabolism` → `Death & Cleanup` → `Spawn finalization` → `Regeneration` とする（摂取エネルギーを身体内で分配してから維持費・餓死判定を行う）。
  - ソート済み全 `PhysicalBond(u, v)` に対し、同時更新・順序不変で $f_{u\to v} = k(E_u - E_v)$ を適用する。`_validate_state()` で各 Cell の結合次数 $\le 4$ と同 Agent 内閉じを強制するため、$k \le 0.25$ では各 Cell の更新後エネルギー $E_i' = (1 - k\deg(i))E_i + k\sum_{j\in N(i)} E_j$ が凸結合となり、追加クリップなしで $0 \le E_i' \le E_{\max}$ および厳密保存（$\sum\Delta E = 0$）が成り立つ。
  - `_reserve_spawn` の早期 `energy_limit` 判定は、隣接 bond から受け取り得る最大エネルギー上限 $(1 - k\deg)E^{\max}_{\text{intake}} + k\deg E_{\max}$ を考慮し、輸送により到達可能な合法 spawn を誤拒否しない。
  - 毎区間・累計の収支台帳に `bond_energy_transferred`（$\sum |f_{u\to v}|$）を、`snapshot()` に `bond_energy_transfer_rate` を記録する。
- **空間不均一な再生マップ（`ResourceGridConfig.regen_map`）:**
  - 任意の `height × width` 非負有限値行列を受け付け、タイルごとに再生量を指定可能とする（`snapshot()["resources"]["regen_map"]` へ保存）。

### 実験条件と実行結果（`outputs\multicellular_bond_transfer_20261213`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.multicellular_ecology --out-dir outputs\multicellular_bond_transfer_20261213 --control-steps 200 --timeout-seconds 120 --transfer-rate 0.2`
- **共通条件:** `9×9` グリッド（`capacity=4.0`, `max_intake=1.5`, `initial_fill=1.0`）、コスト・分離設定は P5-05 と同一、`DeathConfig(kill_at_zero_energy=True, max_age=None)`、無変異、`seed=0`、`200` 制御区間、`max_cells=64`、`timeout_seconds=120.0`（運用保護のみ）。
- **資源パターン:** 市松模様（`(ix+iy) % 2 == 0` が富栄養 `0.9`・奇数タイルが貧栄養 `0.1`、平均再生量 `0.505` で均質対照 `0.5` と総再生予算を近似一致）。
- **診断用多細胞 Founder（`minimal_multicellular_reproducer_genome()`）:** 既存 18 入力の `mask[0]`（input 14）を用いて `bud_gate = 1.0 - mask[0]` とし、孤立 Cell が 1 回 `bud` して 2 細胞結合体で出芽を止め、単細胞 Founder と同じ回転 `reproduce` を行う手組 18→11 CPPN。
- **技術的検証:** 全 6 条件が `status=completed`（発散・タイムアウト 0 件）、全 6 件で独立再実行が完全一致（`all_replays_matched=True`）、保存誤差は資源 $\le 1.02\times 10^{-12}$・Cell エネルギー $\le 1.51\times 10^{-12}$。

| 条件 | 結果 | `agent_birth` | `agent_death` | `buds` | `cell_deaths` | 最大世代 | 最終 Cell / Agent（平均 C/A） | 累計摂取 | 累計結合輸送 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `patchy_multicell_transfer` | 生存 | 42 | 34 | 26 | 52 | 5 | 17 / 9（`1.89`, bonds=8） | 1416.9 | 255.9 |
| `patchy_multicell_no_transfer` | 生存 | 83 | 74 | 124 | 193 | 6 | 15 / 10（`1.50`, bonds=5） | 1526.7 | 0.0 |
| `patchy_unicell_transfer` | 生存 | 117 | 105 | 0 | 105 | 8 | 13 / 13（`1.00`, bonds=0） | 1100.0 | 0.0 |
| `uniform_multicell_transfer` | 生存 | 27 | 19 | 31 | 42 | 5 | 17 / 9（`1.89`, bonds=8） | 1395.5 | 80.8 |
| `uniform_unicell_no_transfer` | 生存 | 55 | 41 | 0 | 41 | 5 | 15 / 15（`1.00`, bonds=0） | 1167.0 | 0.0 |
| `no_regen_multicell_transfer` | 絶滅（t=17） | 2 | 3 | 3 | 6 | 1 | 0 / 0（`0.00`, bonds=0） | 28.0 | 4.0 |

- **観察（事実）:**
  - **身体維持と輸送の効果（市松・多細胞同士の比較）:** 輸送あり（`k=0.2`）では累計輸送 `255.9` が発生し、最終時点で 9 Agent 中 8 個体が 2 細胞結合体を維持（`mean_cells_per_agent=1.89`, `bonds=8`、グリッド外 2 Cell を含む結合体も生存）。一方、輸送なし（`k=0.0`）では貧栄養タイル側の細胞が繰り返し餓死して再出芽する回転が起き、`cell_deaths=193`（輸送ありの 3.7 倍）・`buds=124`（4.8 倍）へ増加し、結合体維持率も低下した（`mean_cells_per_agent=1.50`, `bonds=5`）。
  - **不均一 vs 均質の輸送量差:** 同じ多細胞＋輸送条件でも、市松環境（`255.9`）は均質環境（`80.8`）の約 3.2 倍のエネルギー輸送が生じた。
  - **多細胞 vs 単細胞のトレードオフ:** 多細胞＋輸送は単細胞より最終総 Cell 数（`17` vs `13〜15`）と累計摂取（市松 `1416.9` vs `1100.0`、均質 `1395.5` vs `1167.0`）が高く、死亡数も少ない（市松 `cell_deaths=52` / `agent_deaths=34` vs 単細胞 `105`）。一方で、Agent 数（`9` vs `13〜15`）、累計 `agent_birth`（市松 `42` vs `117`、均質 `27` vs `55`）、最大世代（市松 `5` vs `8`）では単細胞が上回った。
  - **枯渇対照:** `no_regen_multicell_transfer` は区間 17 で絶滅し、初期エネルギー超過後の `agent_birth` は 0 件だった。
- **解釈（観察との分離）と限界:**
  - 本設定（`regen_rich=0.9 > maintenance=0.4`, `max_age=None`）では、富栄養タイルに着地した単細胞は 1 細胞だけで十分な黒字（`+0.5/区間`）を得て単独で高頻度に生殖できるため、結合輸送は**多細胞体の維持・総細胞数・総摂取・貧栄養／グリッド外細胞の生存維持には明確に効いた一方、Agent 数・生殖頻度では単細胞を上回る条件にはなっていない**。
  - すべて手組 Founder・無変異・単一 seed の単独培養比較であり、同一環境での混在競争、変異による多細胞化の自発的獲得、Profile 分化、多様性維持、OEE を示すものではない。
- **成果物:** `outputs\multicellular_bond_transfer_20261213\summary.json`、`multicellular_comparison.png`、`final_spatial_snapshots.png`、および各条件ディレクトリ。
- **テストと確認コマンド:**
  - `tests\test_shared_lifecycle.py`（5 件追加、計 45 件）、`tests\test_shared_lifecycle_ecology.py`（4 件）、`tests\test_multicellular_ecology.py`（新規 3 件）→ 対象 52 件全件 pass。
  - 全スイート `$env:MPLBACKEND='Agg'; python -m pytest tests -q` → **702 passed, 1 failed**（未変更の既存環境依存性能ゲート `tests\test_performance_gate.py::TestPerformanceGate::test_100_cells_200_steps_within_budget` が負荷下 `32.54s > 10s` で 1 件失敗。単独再実行 `python -m pytest tests/test_performance_gate.py -q` は `2 passed in 10.86s`）。

---

## 長期ブランチ第2診断: Profile 役割分化（生殖細胞 `Profile 0` vs 体細胞 `Profile 1`）

**状態:** 承認済み・実行済み  
**問い:** 結合エネルギー輸送（`k=0.2`）＋不均一有限資源（市松 `0.9 / 0.1`）の共有環境において、同一 CPPN を共有しつつ `bud` 誕生の `Profile 1` 細胞を「非生殖の体細胞（Interpreter で `"reproduce"` スロットを除外）」へ分化したとき、またそこに体細胞維持費の特化コスト差（`0.25` vs `0.40`）を別条件で加えたとき、全能多細胞・輸送なし対照・単細胞と比べて、身体維持・死亡率・`agent_birth`・不妊化（`Profile 0` 喪失）はどう変化するか。  
**証拠レベル:** 機構確認および固定 Interpreter 規則・手組 Founder 間の生態対照比較（Profile 分化の進化的獲得、混在競争での優占、Exaptation、OEE の証拠ではない）。

### 追加した契約（opt-in・既存完全互換）

- **`profile_one_reproduce_enabled: bool = True`:** `SharedLifecycleInterpreter`・`_build_lifecycle_interpreter`・`LifecycleAgent`・`SharedLifecycleWorld` に追加。`False` 指定には明示的な `birth_profile` を必須とし、`Profile 1` の Interpreter のみ `slot_defs` から `"reproduce"` を除外する（18 入力・11 出力 Raw Vector 検証は維持）。子孫 Agent へ継承され、`snapshot()["agents"]` と `agent_lineage` に記録される。`Profile 0` 死亡後に `Profile 1` のみ残存した Agent は Profile 書換えを行わず不妊のまま存続する。
- **`EnergyCostConfig.profile_maintenance_costs`（既定 `None`）:** 任意の `(profile -> maintenance_cost)` マッピング（キーは `0` / `1`、値は非負有限実数）を受け付け、ソート済みタプルとして保持する。`_apply_metabolism()` と `_reserve_spawn()` の双方で `maintenance_cost_for(cell.profile)` を適用し、エネルギー収支保存則を厳密に保つ。

### 実験条件と実行結果（`outputs\profile_differentiation_20261213`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.profile_differentiation_ecology --out-dir outputs\profile_differentiation_20261213 --control-steps 200 --timeout-seconds 120 --transfer-rate 0.2 --soma-maintenance 0.25`
- **共通条件:** 市松 `9×9` グリッド（`rich=0.9`, `poor=0.1`, `capacity=4.0`, `max_intake=1.5`, `initial_fill=1.0`）、`DeathConfig(kill_at_zero_energy=True, max_age=None)`、`SeparationConfig(1.5, 0.8)`、無変異、`seed=0`、`200` 制御区間、`max_cells=64`、`timeout_seconds=120.0`（運用保護のみ）。
- **技術的検証:** 全 6 条件 `status=completed`（発散・タイムアウト 0 件）、全 6 件で独立再実行完全一致（`all_replays_matched=True`）、保存誤差は資源 $\le 1.59\times 10^{-12}$・Cell エネルギー $\le 4.49\times 10^{-12}$、全分化条件で `profile1_agent_births = 0`（全 `agent_birth` が `Profile 0` 由来）。

| 条件 | 設定概要 | `agent_birth` | `agent_death` | `buds` | `cell_deaths` | 最大世代 | 最終 P0/P1 | 最終 Agent（不妊 `noP0`） | 累計摂取 | 累計輸送 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `omnipotent_multicell_transfer` | `birth_profile=0`, `k=0.2` | 42 | 34 | 26 | 52 | 5 | 17 / 0 | 9（0） | 1416.9 | 255.9 |
| `soma_interp_only_transfer` | `birth_profile=1`, `m=0.4`, `k=0.2` | 24 | 21 | 18 | 35 | 5 | 4 / 4 | 4（0） | 1070.9 | 260.8 |
| `soma_lower_maint_transfer` | `birth_profile=1`, `m1=0.25`, `k=0.2` | 16 | 10 | 11 | 15 | 4 | 7 / 6 | 7（0） | 1026.2 | 243.9 |
| `soma_interp_no_transfer` | `birth_profile=1`, `m=0.4`, `k=0.0` | 24 | 17 | 98 | 107 | 5 | 3 / 13 | 8（**5**） | 1516.0 | 0.0 |
| `soma_lower_maint_no_transfer` | `birth_profile=1`, `m1=0.25`, `k=0.0` | 50 | 38 | 84 | 114 | 5 | 6 / 15 | 13（**7**） | 1382.4 | 0.0 |
| `unicell_baseline_transfer` | 単細胞, `k=0.2` | 117 | 105 | 0 | 105 | 8 | 13 / 0 | 13（0） | 1100.0 | 0.0 |

- **観察（事実）:**
  - **輸送なしでの不妊化（`P1--P1` 体細胞占有）:** `k=0.0` の分化 2 条件では、貧栄養側の `Profile 0` が餓死した後に残存 `Profile 1` が再び `Profile 1` を出芽する過程が進行し、最終時点で `5/8`（`soma_interp_no_transfer`）および `7/13`（`soma_lower_maint_no_transfer`）の Agent が `Profile 0` を欠く不妊個体となった（`buds=84〜98`, `cell_deaths=107〜114`）。
  - **結合輸送による不妊化抑止と生殖-体細胞ペア維持:** `k=0.2` の分化 2 条件では累計輸送 `243.9〜260.8` により、一時的 `noP0` 最大 `1` に留まり最終時点で不妊 Agent は `0`（全結合体が `Profile 0 -- Profile 1` ペアを維持）。
  - **純粋 Interpreter 制約 vs 維持費特化コスト差の切り分け:** 維持費同一（`0.4`）で `Profile 1` 生殖のみ外した `soma_interp_only_transfer` は、全能多細胞より最終 Agent 数（`4` vs `9`）・`agent_birth`（`24` vs `42`）・累計摂取（`1070.9` vs `1416.9`）が低下した。一方、体細胞維持費を `0.25` とした `soma_lower_maint_transfer` では最終 Agent 数 `7`・総 Cell `13` へ回復し、死亡数は全 6 条件で最少（`cell_deaths=15`, `agent_deaths=10`）となったが、区間 75 以降は出生・死亡とも 0 の静的平衡に留まった。
- **解釈（観察との分離）と限界:**
  - 生殖と栄養収集を別 Profile へ分離した構造は、**同 Agent 内結合輸送があって初めて生殖細胞の維持・不妊化回避として機能する**ことが対照比較で確認された。一方、単一の固定環境・`max_age=None` 下では、特化体細胞は「低死亡・静的維持」へ寄る反面、生殖回転数では全能多細胞や単細胞を上回っていない。
  - 手組 Founder・固定 Interpreter 規則・無変異・単独培養の結果であり、Profile 規則の進化的獲得・混在競争・多様性維持・OEE を示すものではない。
- **成果物:** `outputs\profile_differentiation_20261213\summary.json`、`profile_differentiation_comparison.png`、`final_spatial_snapshots.png`、および各条件ディレクトリ。
- **テストと確認コマンド:** `tests\test_shared_lifecycle.py`（4 件追加、計 49 件）、`tests\test_profile_differentiation_ecology.py`（新規 2 件）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest tests -q` → **709 passed**（回帰なし）。

---

## 長期ブランチ第3診断: 周期反転する不均一資源（環境変動と空間バッファリング）

**状態:** 承認済み・実行済み  
**問い:** 富栄養（`0.9`）・貧栄養（`0.0`）の市松資源グリッドが一定周期（`switch_interval=20`）で反転する共有有限環境（`capacity=2.0`, `energy_max=6.0`）において、結合輸送（`k=0.2`）を持つ多細胞（全能および `Profile 0/1` 分化）は、単細胞および輸送なし多細胞と比べて、絶滅回避・最終可妊 Agent 数・死亡抑制で上回るか。  
**証拠レベル:** 機構確認および手組 Founder 間の生態対照比較（同一世界での混在競争、変異による自発的多細胞進化、多様性維持、OEE の証拠ではない）。

### 追加した契約（opt-in・既存完全互換）

- **`ResourceGridConfig.regen_maps` / `regen_switch_interval`:** 既定 `None` で既存全経路と完全互換。`regen_map` との併用および片方のみの指定は明示的に拒否する。`ResourceGrid.regenerate(control_interval=start)` が `(control_interval // regen_switch_interval) % len(regen_maps)` で現在フェーズの再生マップを適用する（既存在庫の強制消去は行わず、自然な枯渇・再生のみで収支保存則を維持）。`snapshot()["resources"]` に `regen_maps`, `regen_switch_interval`, `active_regen_phase` を記録する。

### 実験条件と実行結果（`outputs\fluctuating_patchy_20261213`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.fluctuating_ecology --out-dir outputs\fluctuating_patchy_20261213 --control-steps 200 --switch-interval 20 --timeout-seconds 120`
- **共通条件:** `9×9` グリッド（`capacity=2.0`, `rich=0.9`, `poor=0.0`, `switch_interval=20`, `max_intake=1.5`, `initial_fill=1.0`）、`initial_energy=6.0`, `energy_max=6.0`、`DeathConfig(kill_at_zero_energy=True, max_age=None)`、`SeparationConfig(1.5, 0.8)`、無変異、`seed=0`、`200` 制御区間、`max_cells=64`、`timeout_seconds=120.0`（運用保護のみ）。
- **技術的検証:** 全 6 条件 `status=completed`（発散・タイムアウト 0 件）、全 6 件で独立再実行完全一致（`all_replays_matched=True`）、保存誤差は資源 $\le 8.53\times 10^{-13}$・Cell エネルギー $\le 1.40\times 10^{-12}$、分化 2 条件とも `profile1_agent_births = 0`。

| 条件 | 結果 | `agent_birth` | `agent_death` | `buds` | `cell_deaths` | 最大世代 | 最終 P0/P1 | 最終 Agent（不妊 `noP0`） | 累計摂取 | 累計輸送 |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `flip_unicell` | **絶滅（t=163）** | 37 | 38 | 0 | 38 | 6 | 0 / 0 | **0**（0） | 332.8 | 0.0 |
| `flip_omnipotent_transfer` | 生存 | 21 | 19 | 12 | 28 | 4 | 6 / 0 | 3（0） | 608.6 | 198.0 |
| `flip_soma_lower_maint_transfer` | 生存 | 14 | 11 | 13 | 20 | 4 | 4 / 4 | **4**（0） | 514.3 | 125.8 |
| `flip_omnipotent_no_transfer` | 生存 | 46 | 45 | 99 | 142 | 4 | 4 / 0 | 2（0） | 730.3 | 0.0 |
| `flip_soma_no_transfer` | **機能的絶滅** | 6 | 4 | 16 | 17 | 4 | 0 / 6 | 3（**3 全件不妊**） | 387.8 | 0.0 |
| `static_unicell_control` | 生存 | 44 | 42 | 0 | 42 | 7 | 3 / 0 | 3（0） | 347.1 | 0.0 |

- **観察（事実）:**
  - **単細胞の絶滅と静的対照との切り分け:** 同一の `capacity=2.0, energy_max=6.0` でも静的市松（`static_unicell_control`）では単細胞が 200 区間生存（最終 3 Agent・最大世代 7）したのに対し、周期反転ありの単細胞（`flip_unicell`）は区間 163 で絶滅した。
  - **結合輸送あり多細胞・役割分化の生存と継続再生産:** 反転環境でも `flip_omnipotent_transfer`（最終 3 Agent / 6 Cell、`cell_deaths=28`, `xfer=198.0`）および `flip_soma_lower_maint_transfer`（全 6 条件中最多の可妊 4 Agent / 8 Cell、`P0/P1=4/4`, `noP0=0`, 最少の `cell_deaths=20`, `agent_deaths=11`, `xfer=125.8`）は 200 区間生存し、区間 120〜200 にかけても新規 `agent_birth` が継続した（静的市松のときのような区間 75 での完全停止は起きなかった）。
  - **輸送なし対照での破綻:** 反転＋輸送なしの分化条件（`flip_soma_no_transfer`）では `Profile 0` が全滅（`P0/P1=0/6`）し、区間 60 以降は出生 0・残存 3 Agent すべて不妊体細胞ペアとなる機能的絶滅に至った。反転＋輸送なしの全能多細胞（`flip_omnipotent_no_transfer`）も `cell_deaths=142`・`buds=99`（輸送ありの 5〜7 倍の細胞死）の末に最終 2 Agent まで縮小した。
- **解釈（観察との分離）と限界:**
  - 多細胞性を名指しで優遇せず「空間不均一な資源の時間反転」という世界法則だけで、**単細胞は絶滅し、異色タイルにまたがる結合輸送あり多細胞および生殖-体細胞分化個体が生き残って再生産を続ける生態的逆転**が初めて観測された。
  - 手組 Founder・無変異・単一 seed・単独培養の条件比較であり、同一環境での直接混在競争や変異からの自発的多細胞獲得・維持は次段階の検証課題である。
- **成果物:** `outputs\fluctuating_patchy_20261213\summary.json`、`fluctuating_comparison.png`、`final_spatial_snapshots.png`、および各条件ディレクトリ。
- **テストと確認コマンド:** `tests\test_shared_lifecycle.py`（3 件追加、計 52 件）、`tests\test_fluctuating_ecology.py`（新規 2 件）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest tests -q` → **714 passed**（回帰なし）。

---

## 長期ブランチ第4診断: 環境変動 vs 静的環境での複数 seed 変異あり自律生態比較

**状態:** 承認済み・実行済み  
**問い:** 外部順位選択なし・生殖時 CPPN 変異あり（`MutationConfig`）の共有有限環境において、反転市松（`switch_interval=20`）と静的市松で、(1) 多細胞 Founder（全能および `Profile 0/1` 分化）の生存率・身体規模（`mean_cells_per_agent`, `max_cells_per_agent`, `buds`）に環境差が生じるか、(2) 単細胞 Founder（`bud_gate=0.0`）から変異によって多細胞化（`bud > 0`）が自発的に出現・定着するか。  
**証拠レベル:** 複数 seed（5 seeds）での遺伝的変異と暗黙選択への応答の観察（ランダム初期個体からの生殖獲得、同一世界での混在競争、構造変異、累積進化・OEE の証拠ではない）。

### 実験条件と実行結果（`outputs\fluctuating_evolution_20261213`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.fluctuating_evolution --out-dir outputs\fluctuating_evolution_20261213 --control-steps 300 --switch-interval 20 --seeds 0,1,2,3,4 --timeout-seconds 120`
- **共通条件（シミュレーション本体無変更）:** `9×9` グリッド（`capacity=2.0`, `rich=0.9`, `poor=0.0`, `max_intake=1.5`, `initial_fill=1.0`）、`initial_energy=6.0`, `energy_max=6.0`、`k=0.2`、`DeathConfig(kill_at_zero_energy=True, max_age=None)`、`SeparationConfig(1.5, 0.8)`、`MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)`、`max_cells=64`、`300` 制御区間（3,000 物理ステップ）、`timeout_seconds=120.0`（運用保護のみ）。
- **技術的検証:** 全 26 run（変異 5 群×5 seed＋無変異クローン 1 run）が `status=completed`（発散・タイムアウト 0 件）、全 26 件で独立再実行完全一致（`all_replays_matched=True`）、全件で収支保存誤差 $< 10^{-8}$、`flip_soma_mutate` 全 5 seed で `profile1_agent_births = 0`。

| 群（条件） | 生存（可妊） | 絶滅区間 | 平均最終 Agent | 平均最終 Cell | 生存平均 C/A | 最大 C/A | 平均 `birth` | 平均 `bud` | 平均最大世代 | `bud>0` seed | `3+` 細胞 seed |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `flip_multicell_mutate` | **5/5**（5/5） | — | 5.20 | 10.00 | 1.93 | 2 | 27.0 | 17.4 | 4.0 | 5/5 | 0/5 |
| `static_multicell_mutate` | **5/5**（5/5） | — | 4.40 | 8.60 | 1.95 | 2 | 26.6 | 35.4 | 4.2 | 5/5 | 0/5 |
| `flip_soma_mutate`（`m1=0.25`） | **5/5**（5/5） | — | **5.40** | **10.40** | **1.97** | 2 | 16.0 | 11.2 | 3.8 | 5/5 | 0/5 |
| `flip_unicell_mutate` | **1/5**（1/5） | 98, 150, 172, 188 | 2.00 | 4.60 | 2.30 | **10** | 66.6 | 14.8 | 6.6 | 2/5 | 2/5 |
| `static_unicell_mutate` | **4/5**（4/5） | 91 | 2.60 | 2.80 | 1.08 | 3 | 42.6 | 4.2 | 6.4 | 1/5 | 1/5 |
| `flip_multicell_clone` | **0/1**（0/1） | 298 | 0.00 | 0.00 | 0.00 | 2 | 31.0 | 14.0 | 4.0 | 1/1 | 0/1 |

- **観察（事実）:**
  - **多細胞 vs 単細胞の複数 seed 生存率差:** 反転環境（300 区間）で変異あり単細胞（`flip_unicell_mutate`）は **1/5（20%）** しか生存できなかった（静的対照 `static_unicell_mutate` は **4/5 = 80%**）のに対し、変異あり多細胞は全能（`flip_multicell_mutate`）**5/5（100%）**・生殖-体細胞分化（`flip_soma_mutate`）**5/5（100%、平均最終 Agent `5.40`・Cell `10.40`・平均 C/A `1.97` で全群最高、全件可妊）** が生存した。
  - **無変異クローン vs 変異あり多細胞:** 300 区間まで延長すると、無変異の `flip_multicell_clone` は区間 298 で絶滅（`0/1`）した一方、変異ありの多細胞 2 群は計 **10/10** が生存し、最終時点の生存 Agent はすべて固有の遺伝子型を持っていた（`mean_unique_genomes_final = 5.2 / 5.4`）。
  - **単細胞 Founder からの自発的多細胞化（`flip_unicell_mutate` seed 1 の系統追跡）:** `flip_unicell_mutate` で唯一生存した seed 1（最終 10 Agent / 23 Cell、形態分布 `{1: 8, 7: 1, 8: 1}`、`max_c/a=10`, `buds=68`, `xfer=72.6`, `gen=9`）の `lineage.json` を追跡すると、単細胞系統が区間 238 まで存続した後、2 つの独立な枝（`agent-000091` gen 6・区間 238、および `agent-000122` gen 5・区間 295）で node 22（`bud_gate`, bias $\approx 0.04$）の活性化関数が `tanh → gaussian` へ変異したことで `gaussian(0.04) ≈ 0.998 > 0.5` となり、7〜8 細胞（最大 10 細胞）の結合体へ移行して区間 300 まで存続した。なお seed 3 も `buds=6, max_c/a=3` を一時的に生じたが区間 150 で絶滅し、`static_unicell_mutate` でも seed 3 のみ 1 個体が 2 細胞化（最終 `{1: 2, 2: 1}`）した。
  - **多細胞 Founder の身体規模固定:** `flip_multicell_mutate`・`static_multicell_mutate`・`flip_soma_mutate` の全 15 run で `max_c/a = 2`（3 細胞化 0/15）に留まり、`bud_gate = 1.0 - mask[0]` の 2 細胞上限を破る変異は 300 区間内に出現しなかった。
- **解釈（観察との分離）と限界:**
  - 反転環境での「単細胞低生存（1/5）vs 結合輸送あり多細胞・分化高生存（5/5・5/5）」および静的対照（単細胞 4/5）との乖離は、単一 seed の偶然ではなく複数 seed で再現した。また、無変異クローン（区間 298 絶滅）に対して変異あり多細胞が 10/10 生存した点は、パラメータ変異による系統のばらつきが反転環境での後期絶滅回避に寄与し得ることを示唆する（ただし無変異は 1 seed 対照）。
  - `flip_unicell_mutate` seed 1 の 7〜8 細胞化は「単細胞 Founder から変異で実際に結合多細胞体が自発出現し、結合輸送を伴って存続した」具体例ではあるが、単細胞系統自体が区間 238 まで生き延びた後に 1 回の `gaussian` 活性化変異で起きた現象であり、「反転環境が単細胞からの多細胞進化を安定的に駆動した」と一般化するには至らない（5 seed 中 1 生存、かつ生存 10 Agent 中 8 個体は 1 細胞）。
  - 固定構造パラメータ変異・単独培養の結果であり、同一世界での直接混在競争、`birth_profile` 変異、構造変異、累積進化・OEE を示すものではない。
- **成果物:** `outputs\fluctuating_evolution_20261213\summary.json`、`evolution_comparison.png`、`evolution_summary.png`、および全 26 run ディレクトリ。
- **テストと確認コマンド:** `tests\test_fluctuating_evolution.py`（新規 2 件）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest tests -q` → **716 passed**（回帰なし）。

---

## 長期ブランチ第5診断: 無変異の単細胞型と多細胞型の混在競争

**状態:** 承認済み・実行済み。混在4条件すべてで300区間後に多細胞型由来の系統だけが残った。ただし、同じマスで不足資源を両系統が同時に分け合った観測は、同型対照を含む全8条件で0件だった。

**問い:** 焦点となる始祖の型・位置・登録順を固定し、相手の型だけを変えると、300区間後に残る系統は変わるか。第4診断では単細胞型の子孫も変異で多細胞化したため、今回は変異を切る。1始祖の単独培養では初期密度と総エネルギーも変わるため、同型2始祖を対照とする。

### 2始祖の契約と測定

- `SharedLifecycleWorld` の既存 `genome` に `second_genome` と登録順の `founder_positions` を両方指定する。片方だけの指定、18入力11出力でない Genome、不正な2次元座標、中心間距離1未満、2細胞を収容できない上限は拒否する。両方とも省略すれば従来の1始祖経路・出力形式を維持する。
- 各始祖は親なし・世代0で、独立した Genome と Interpreter を持つ。種 Cell は各1個、Profile 0、発生座標・State・速度・年齢はゼロ、初期結合なし。世界座標は位置由来の乱数を割り当てる前に設定する。初期配置は出生に数えない。`root_agent` は先に登録した始祖を指す。初期エネルギーは各6、`cumulative_balance["initial_energy"]` は合計12。
- 2始祖時だけ系統記録に `founder_agent_id` を保持し、子孫は親の値を継承する。始祖の死亡や個体の細胞数によって分類を変えない。摂取時に始祖を直接参照できるようにし、集計時は親子関係から独立に根・世代・無変異の Genome hash を照合する。各区間末の始祖別 Agent・Cell 実数を、成功した `agent_birth` と `bud`、`agent_death` と `cell_death` から復元した数と突き合わせる。
- `shared_scarce_tiles` は、配分前の在庫が上限適用後の総需要を下回り、両始祖の系統が実際に正の量を受け取ったマス数。`ResourceGrid.harvest` の既存配分を変えず、摂取直後・死亡出生前に数える。同じマスに何細胞いても1区間1件。空のマス、需要を満たしたマス、同じ始祖の子孫だけが分け合ったマスは含めない。

### 条件と結果（`outputs\co_culture_fixed_v1`）

`U` は `minimal_reproducer_genome()`、`M` は `minimal_multicellular_reproducer_genome()` の手組み始祖。配置名は左下 `L=(-1,-1)`、右上 `R=(1,1)` の順。両地点とも初期の再生量は0.9。登録順は `LR` と `RL` を試し、位置と Genome を組で入れ替える。第3診断の反転市松・一律維持費を使用した（9×9、マス幅1、容量2、初期満杯、再生量0.9と0を20区間ごとに反転、摂取上限1.5、エネルギー上限6、維持費0.4、結合輸送率0.2）。全能型の Profile 0、無変異、外部選択なし、枯渇死あり、寿命上限なし。`seed=0`、最大64細胞、300制御区間、1回120秒は運用上限のみ。

登録順を入れ替えても、始祖の位置に対応付けた全時系列が一致したため、表は2順をまとめた。各欄は **L / R**。絶滅は0始まりの `control_interval` で最初に系統の Agent 数がゼロになった区間、`—` は観測終了まで生存を示す。200・300区間完了時はそれぞれ区間番号199・299の末尾。

| 配置 | 200区間後 Agent | 300区間後 Agent | 最終 Cell | 子孫 Agent 出生 | Agent 死亡 | 絶滅区間 |
|---|---:|---:|---:|---:|---:|---:|
| UU | 0 / 0 | 0 / 0 | 0 / 0 | 22 / 11 | 23 / 12 | 110 / 48 |
| UM | 0 / 5 | 0 / 5 | 0 / 10 | 3 / 27 | 4 / 23 | 78 / — |
| MU | 3 / 0 | 1 / 0 | 2 / 0 | 24 / 14 | 24 / 15 | — / 69 |
| MM | 2 / 3 | 3 / 0 | 6 / 0 | 15 / 15 | 13 / 16 | — / 213 |

**観察:** 右上の M は、左下が M のときは区間213で絶滅したが、U のときは最終5 Agent が残った。左下の M は逆に、相手が M なら最終3 Agent、U なら1 Agent だった。混在の M は最後の100区間にも UM で9件、MU で5件の子孫出生があり、最終個体はすべて2細胞だった。U は同型対照でも両系統が絶滅し、混在での絶滅は左下では早まり（110 → 78）、右上では遅くなった（48 → 69）。

**解釈と限界:** 相手の型を変えたときの差は位置によって異なる。混在で M だけが残ったことから、M が資源を奪って U を絶滅させたとは言えない。同時分配0件でも、先行した資源枯渇、押し合い、出生場所の遮断は否定できない。観測した最大細胞数は13で上限には達していない。登録順と再実行は独立した乱数試行ではない。手組み2型・固定配置・単一 seed での結果であり、多細胞性だけの因果効果、進化による獲得、長期共存、OEE の証拠とはしない。

### 再現と成果物

- 実行: `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.co_culture --out-dir outputs\co_culture_fixed_v1 --control-steps 300`。再実行時は別の空の出力先を指定する。
- 8条件と各1回の独立再実行の全16回が300区間（3,000物理ステップ）完走。全8組で時系列・イベント・系統・収支履歴・初期／最終状態が一致した。区間・累積を通じた最大絶対誤差は資源 `3.70e-13` 以下、Cell エネルギー `2.55e-12` 以下（許容 `1e-8`）。時間切れ・発散・照合不一致・成果物欠落は、再実行のみでも失敗とし、当該組を生態の判定から外す。
- `summary.json` と `comparison.png`、各条件（例 `UM_RL`）とその `replay` 配下に `metadata.json`、`initial_snapshot.json`、`metrics.csv` / `metrics.npz`、`events.json`、`lineage.json`、`balance_history.json`、`final_snapshot.json` を保存。`founder_0` / `founder_1` は位置ではなく登録順を表す。実験時の HEAD は `334a4e8` で未コミットの実装を含む。対象ソースの SHA-256 と環境は各 `metadata.json` に記録した。
- `tests\test_shared_lifecycle.py` と `tests\test_co_culture.py` に計9件追加。全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **725 passed**。

---

## 長期ブランチ第6診断: 自律生態における `birth_profile` 変異と役割分化の暗黙選択

**状態:** 承認済み・実行済み（全 30 run + 30 独立再実行完走・完全一致）  
**問い:** 反転市松（`switch_interval=20`, `k=0.2`）・`Profile 1` 非生殖固定の共有有限環境において、全能多細胞始祖（`birth_profile=0`）から出発したとき、生殖時の `birth_profile` 変異（`0 ↔ 1`, 確率 `0.10`）によって生殖-体細胞分化（`birth_profile=1`）が自律的に出現・継承・定着するか。また、その定着比率は体細胞維持費優位（`m1=0.25` vs `m1=0.40`）に依存するか。  
**証拠レベル:** 複数 seed（5 seeds）での `birth_profile` 遺伝的変異・継承・コスト条件依存の暗黙選択応答の比較（Interpreter スロット割当の進化、単細胞からの同時多細胞化、CPPN 構造変異、混在競争での優占、累積進化・OEE の証拠ではない）。

### 追加した生殖時 `birth_profile` 変異契約（opt-in・既存完全互換）

- **`LifecycleAgent.inherit_offspring(..., flip_birth_profile: bool = False)`:** `bool` を検証し、`True` のとき明示的 `birth_profile`（`0` / `1`）を `1 - self._birth_profile` へ反転する（レガシー `birth_profile=None` に対する `True` は `ValueError` で拒否）。`False` のときは親の `_raw_birth_profile` をそのまま継承する。
- **`SharedLifecycleWorld(..., birth_profile_mutation_prob: float = 0.0)`:** `bool` 不可・有限実数・`[0.0, 1.0]` を検証し、`prob > 0.0` かつ `birth_profile is None` を拒否する。既定 `0.0` では乱数を一切引かず既存全経路と完全互換。
- **独立 RNG ストリームと不変条件:** `reproduce` 成立時、`prob > 0.0` のみ CPPN 変異（`0x4D555441`）と独立した `SeedSequence([self.seed, 0x4250524F, int(child_agent_order)])` から 1 回引き、`< prob` で `flip_birth_profile=True` とする。子孫の種 Cell 自身は常に `Profile 0`（`profile_one_reproduce_enabled=False` 下でも生殖可能、`bud` の子 Cell のみ `agent.birth_profile` と維持費 `m1` を適用）、成熟 Cell の Profile 固定、4 境界、収支保存則、および CPPN `mutations` / `mutation_count` との分離を維持する。
- **記録と三者整合性チェック:** `agent_birth` イベントに `birth_profile_mutated: bool`、`snapshot()` に `birth_profile_mutation_prob`、`experiments\shared_lifecycle\ecology.py` の `METRIC_COLUMNS` に `birth_profile0_agents` / `birth_profile1_agents` / `cumulative_birth_profile_mutations`（毎区間は `world.agents` とイベント増分カウンタから計算）を追記した。`run_single_ecology()` 終了時に、始祖（`parent_agent_id is None`）を除く `lineage` の親子 `birth_profile` 反転集合・`agent_birth` イベントのフラグ集合・時系列末尾カウンタの三者一致を検証する。

### 実験条件と実行結果（`outputs\birth_profile_evolution_v1`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.birth_profile_evolution --out-dir outputs\birth_profile_evolution_v1 --control-steps 300 --switch-interval 20 --seeds 0,1,2,3,4 --bp-mutation-prob 0.10 --timeout-seconds 120`（再実行時は別の空の出力先を指定）。
- **共通条件:** 第 4 診断と同一の反転市松 `9×9`（`capacity=2.0`, `rich=0.9`, `poor=0.0`, `switch_interval=20`, `max_intake=1.5`, `initial_fill=1.0`）、`initial_energy=6.0`, `energy_max=6.0`, `k=0.2`, `m0=0.4`, `contraction_cost_rate=0.2`, `bud_cost=1.0`, `reproduce_cost=2.0`, `reproduce_min_energy=4.0`, `DeathConfig(True, None)`, `SeparationConfig(1.5, 0.8)`, `profile_one_reproduce_enabled=False`、手組多細胞始祖 `minimal_multicellular_reproducer_genome()`、`seeds=(0,1,2,3,4)`、`300` 制御区間（3,000 物理ステップ）、`max_cells=64`、`timeout_seconds=120.0`（運用保護のみ）。CPPN 変異あり条件は `MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)`。
- **技術的検証:** 全 30 run が `status=completed`（発散・タイムアウト 0 件）、全 30 run で独立再実行が完全一致（`all_replays_matched=True`）、保存誤差は資源 $\le 1.31\times 10^{-12}$・Cell エネルギー $\le 4.15\times 10^{-12}$（許容 `1e-8`）、全 30 run で `profile1_agent_births = 0`、三者整合性チェック全件通過。

| 条件 | 設定概要 | 生存（可妊） | 絶滅区間 | 平均最終 Agent（`bp0 / bp1`） | 生存平均 `bp1` 比率（合算） | `bp1` 出生 / 最終残存 / 過半数 seed | 平均反転数（`0→1 / 1→0`） | 最終 P0/P1 Cell（`noP0`） | 平均 `birth` / 最大世代 |
|---|---|---|---:|---|---|---|---:|---|---:|
| `bp_only_lower_maint` | `bp_prob=0.10`, CPPN固定, `m1=0.25` | **3/5**（3/5） | 298, 298 | 2.40（1.60 / 0.80） | 0.333（0.333） | 5 / 2 / **1** | 2.80（2.20 / 0.60） | 4.00 / 0.80（0.00） | 32.0 / 4.00（max 4） |
| `bp_only_equal_maint` | `bp_prob=0.10`, CPPN固定, `m1=0.40` | **1/5**（1/5） | 298×4 | 0.60（0.40 / 0.20） | 0.333（0.333） | 5 / 1 / 0 | 2.60（2.40 / 0.20） | 1.00 / 0.20（0.00） | 29.2 / 4.00（max 4） |
| `bp_cppn_lower_maint` | `bp_prob=0.10`, CPPN変異, `m1=0.25` | **5/5**（5/5） | — | **5.60**（4.80 / 0.80） | **0.156**（**0.143**） | 5 / **3** / 0 | 2.80（2.60 / 0.20） | 10.00 / 0.80（0.00） | 30.6 / 4.60（max 7） |
| `bp_cppn_equal_maint` | `bp_prob=0.10`, CPPN変異, `m1=0.40` | **5/5**（5/5） | — | 5.40（5.20 / 0.20） | 0.067（0.037） | 5 / 1 / 0 | 2.80（2.60 / 0.20） | 10.40 / 0.20（0.00） | 28.0 / 4.20（max 5） |
| `fixed_bp0_cppn` | `bp_prob=0.0`, CPPN変異, 始祖 `bp=0` | 5/5（5/5） | — | 5.20（5.20 / 0.00） | 0.000（0.000） | 0 / 0 / 0 | 0.00（0.00 / 0.00） | 10.00 / 0.00（0.00） | 27.0 / 4.00（max 5） |
| `fixed_bp1_cppn` | `bp_prob=0.0`, CPPN変異, 始祖 `bp=1`, `m1=0.25` | 5/5（5/5） | — | 5.40（0.00 / 5.40） | 1.000（1.000） | 5 / 5 / 5 | 0.00（0.00 / 0.00） | 5.00 / 5.40（0.40） | 16.0 / 3.80（max 6） |

- **観察（事実）:**
  - **CPPN 固定での生存差と `bp=1` 系統継承:** `bp_only_equal_maint`（`m1=0.40`）では 5 seed 中 4 件が第 4 診断の無変異クローンと同じ区間 298 で絶滅（生存 1/5）した一方、`bp_only_lower_maint`（`m1=0.25`）では **3/5**（seed 0, 1, 4）が生存した。特に `bp_only_lower_maint` seed 4 では区間 19 の反転後に `bp=1` が累計 14 Agent（うち `1→1` の親子継承が **13 件**）生まれ、最終時点で **4 Agent 中 3 個体（75%、うち 2 個体が継承子孫）** を占めた（同じ seed 4 の `m1=0.40` では `1→1` 継承 1 件・最終 `bp1=1/3`）。なお `bp_only_lower_maint` seed 1 は `0→1` が 5 回・`1→0` が 1 回起きた末に区間 298 絶滅を回避したが、最終残存は `bp=0` の 4 Agent のみだった。
  - **CPPN 変異併用での維持費依存の `bp=1` 残存差:** `bp_cppn_lower_maint` と `bp_cppn_equal_maint` はともに 5/5 生存・全 5 seed で `bp=1` 出生・平均反転数 `2.80`（`0→1: 2.60`, `1→0: 0.20`）と変異供給は同一だったが、最終 `bp=1` 残存は `m1=0.25` で **3/5 seed・合算 14.3%（4/28 Agent）** に対し、`m1=0.40` では **1/5 seed・合算 3.7%（1/27 Agent）** に留まった。特に seed 4 では同一の初出区間（t=12）から、`m1=0.25` では累計 15 Agent（`1→1` 継承 **13 件**、最終残存 1 個体も継承子孫）が生まれた一方、`m1=0.40` では `1→1` 継承 2 件・最終残存 0 で消失した。
  - **不完全定着と生殖回転トレードオフ:** `bp_cppn_lower_maint` の全 5 seed でも `bp=1` が過半数に達した run はなく（`dom=0/5`, 最大 33%）、seed 0（最終 `bp1=2`）・seed 1（最終 `bp1=1`）の最終残存 `bp=1` は新規変異個体だった。固定対照でも `fixed_bp0_cppn`（平均 `births=27.0`）は `fixed_bp1_cppn`（平均 `births=16.0`, seed 4 で `noP0=2` の不妊個体も発生）より高い生殖回転数を示した。
- **解釈（観察との分離）と限界:**
  - `m1=0.25` と `m1=0.40` の対照比較により、`birth_profile` 変異で生じた `Profile 1` 体細胞分化は、体細胞維持費優位がある条件では複数 seed で生存率向上・`1→1` 系統継承・最終残存比率増加として現れ、維持費優位がない条件では大半の seed で排除・絶滅に向かう傾向が観察された。
  - 一方、300 区間（最大世代 3〜7）・5 seed・`m1=0.25` の範囲では、`bp=0` の 2 細胞生殖回転の速さと混在する形になり、`bp=1` が全集団を置き換えて固定化する（優占する）には至っていない。手組多細胞始祖と固定の非生殖 Interpreter を前提としており、Interpreter 自体の進化、単細胞からの同時多細胞化、構造変異、累積進化・OEE は実証しない。
- **成果物と検証:**
  - `outputs\birth_profile_evolution_v1\summary.json`、`birth_profile_comparison.png`、`birth_profile_summary.png`、および全 30 run ディレクトリ（各 `metadata.json`, `metrics.csv/.npz`, `events.json`, `lineage.json`, `final_snapshot.json`）。実験時の HEAD は `dd3f935` で未コミットの実装を含む（対象ソース SHA-256 と環境は `summary.json` と各 `metadata.json` に記録）。
  - `tests\test_shared_lifecycle.py`（4 件追加、計 62 件）および `tests\test_birth_profile_evolution.py`（新規 3 件）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **732 passed**（回帰なし）。

---

## 長期ブランチ第7診断: 自律生態における CPPN 構造変異と形態・グラフ進化

**状態:** 承認済み・実行済み（全 25 run + 25 独立再実行完走・完全一致）  
**問い:** 反転市松（`switch_interval=20`, `k=0.2`）・全能 `birth_profile=0`・一律維持費 `0.40` の共有有限環境において、`CPPNGenome.split_connection` / `add_connection` を生殖時の構造変異として opt-in 接続したとき、(1) 多細胞始祖（初期隠れ 0・10 接続・2 細胞上限）でグラフ成長や 3 細胞以上の形態出現・生存差が生じるか、(2) 単細胞始祖（初期隠れ 0・9 接続・`max_cells=64`）でパラメータ変異のみ対照と比べて自発的多細胞化や生存率が変化するか。  
**証拠レベル:** 複数 seed（5 seeds）での構造変異の遺伝的継承・グラフサイズ変化・形態規模・生存率の比較（削除変異、交叉・NEAT 種分化、Interpreter / Profile 進化、ランダム初期個体からの生殖獲得、OEE の証拠ではない）。

### 追加した生殖時構造変異契約（opt-in・既存完全互換）

- **`StructuralMutationConfig` と `CPPNGenome.mutate_structure(config, rng)`（`simulation\cppn.py`）:** `split_prob`, `add_prob`（有限 `[0, 1]`・和 $\le 1.0$）、`max_hidden`, `max_connections`（非負整数）、`add_weight_range`（正有限）を検証する正規 API を追加（既存 P4-03 の `experiments\cppn_diagnostic\structure.py` は無変更）。親グラフが上限超過なら `ValueError`。1 生殖につき最大 1 操作（`none` / `split` / `add`）を行い、上限到達や接続ゼロ・合法接続なしは `applied=False` と `reason`（`connection_limit` / `hidden_limit` / `no_connection_to_split` / `no_legal_connection`）で見送り記録して親ゲノムをそのまま返す。`(split_prob, add_prob) == (0.0, 0.0)` は RNG を消費しない。
- **`SharedLifecycleWorld(..., structural_mutation_config: StructuralMutationConfig | None = None)`:** 構築時に全始祖ゲノムのサイズ上限を検証。既定 `None` では `_structural_mutation_rng` を構築せず既存全経路と完全互換。`reproduce` 成立時、パラメータ変異（`0x4D555441`）→ 構造変異（独立ストリームタグ `0x53545255` `'STRU'`）の順に適用する（そのため、ある出生で新設されたノード・接続のパラメータ変異は次世代以降から適用される）。
- **記録と三者整合性チェック:** `agent_lineage` に `hidden_nodes`・`connection_count`、`agent_birth` イベントに `structural_mutation: dict | None`、`snapshot()` に `structural_mutation_config`、`experiments\shared_lifecycle\ecology.py` の `METRIC_COLUMNS` に `mean_hidden_nodes` / `mean_connections` / `cumulative_structural_mutations`（毎区間は `world.agents` とイベント増分カウンタから計算）を追記。CPPN パラメータ `mutations` / `mutation_count` との分離を維持し、`run_single_ecology()` 終了時に始祖を除く `lineage` の親子 `(delta_hidden, delta_connections)`・`agent_birth["structural_mutation"]`・時系列末尾カウンタの三者一致を検証する。

### 実験条件と実行結果（`outputs\structural_evolution_v1`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.structural_evolution --out-dir outputs\structural_evolution_v1 --control-steps 300 --switch-interval 20 --seeds 0,1,2,3,4 --split-prob 0.10 --add-prob 0.10 --max-hidden 6 --max-connections 20 --timeout-seconds 120`（再実行時は別の空の出力先を指定）。
- **共通条件:** 第 4・第 6 診断と同一の反転市松 `9×9`（`capacity=2.0`, `rich=0.9`, `poor=0.0`, `switch_interval=20`, `max_intake=1.5`, `initial_fill=1.0`）、`initial_energy=6.0`, `energy_max=6.0`, `k=0.2`, `m0=0.4`（一律維持費）, `DeathConfig(True, None)`, `SeparationConfig(1.5, 0.8)`, `birth_profile=0`, `profile_one_reproduce_enabled=True`, `birth_profile_mutation_prob=0.0`, `seeds=(0,1,2,3,4)`, `300` 制御区間（3,000 物理ステップ）, `max_cells=64`, `timeout_seconds=120.0`（運用保護のみ）。パラメータ変異は `MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)`、構造変異は `StructuralMutationConfig(0.10, 0.10, 6, 20, 1.0)`。
- **技術的検証:** 全 25 run が `status=completed`（発散・タイムアウト 0 件）、全 25 run で独立再実行が完全一致（`all_replays_matched=True`）、保存誤差は資源 $\le 1.43\times 10^{-12}$（実測最大 `1.421e-12`）・Cell エネルギー $\le 4.15\times 10^{-12}$（許容 `1e-8`）、三者整合性チェック全件通過。全 25 run でブロック件数は `0`、`multicell_param_only` / `unicell_param_only` は第 4 診断の対応群と完全一致した。

| 条件 | 始祖 / 変異設定 | 生存 | 平均最終 Agent / Cell | 生存平均 C/A（最大） | `bud>0` / `3+` 出現 / 最終 `3+` | 平均構造変異（`split / add`） | 最終生存平均 隠れ/接続（全seed最大） | 平均 `birth` / 最大世代 |
|---|---|---|---:|---|---|---:|---|---:|
| `multicell_struct_only` | 多細胞 / 構造のみ | **1/5** | 0.20 / 0.40 | 2.00（2） | 5 / 0 / 0 | 5.60（2.60 / 3.00） | 0.00 / 11.00（1 / 12） | 29.6 / 4.20（max 5） |
| `multicell_param_only` | 多細胞 / パラメータのみ | **5/5** | 5.20 / 10.00 | 1.93（2） | 5 / 0 / 0 | 0.00（0.00 / 0.00） | 0.00 / 10.00（0 / 10） | 27.0 / 4.00（max 5） |
| `multicell_param_plus_struct` | 多細胞 / パラメータ＋構造 | **5/5** | **5.40** / **10.40** | 1.93（2） | 5 / 0 / 0 | 5.00（2.40 / 2.60） | 0.11 / 10.23（1 / 13） | 29.0 / 4.00（max 5） |
| `unicell_param_only` | 単細胞 / パラメータのみ | **1/5** | 2.00 / 4.60 | 2.30（10） | 2 / 2 / 1 | 0.00（0.00 / 0.00） | 0.00 / 9.00（0 / 9） | 66.6 / 6.60（max 9） |
| `unicell_param_plus_struct` | 単細胞 / パラメータ＋構造 | **1/5** | 0.20 / 1.60 | 8.00（**15**） | 2 / 2 / 1 | 9.00（3.60 / 5.40） | 0.00 / 9.00（2 / 12） | 47.6 / 5.80（max 6） |

- **観察（事実）:**
  - **構造変異の系統継承と生存（多細胞群）:** `multicell_struct_only` では 4/5 seed が無変異クローンと同じ区間 298 で絶滅したが、seed 1 では区間 92 で `add_connection(26→28, weight=-0.572)` を獲得した `agent-000008` から **10 子孫**（同 run 内の別枝 `agent-000002` の `split` 系統 8 子孫を含め、構造変異系統の子孫は run 全体で計 18 件）が生まれ、接続 11 本を継承した第 5 世代個体（`agent-000024`）が区間 300 まで生存した。`multicell_param_plus_struct` では 5/5 生存し、4/5 seed（seed 1, 2, 3, 4）で最終時点に構造変異を持つ個体（隠れ 1 または接続 11〜12 本）が残存した（seed 1 で 2/5 Agent・子孫 8 件、seed 3 で子孫 14 件）。
  - **多細胞始祖での 2 細胞上限（3 細胞化 0/10）とその実測原因:** `multicell_struct_only` と `multicell_param_plus_struct` の全 10 run（計 53 回の構造変異）で `max_cells_per_agent = 2` に留まった。`events.json` を照合すると、全 10 run で `bud_gate`（node 22）を宛先とする新規 `add_connection` は **0 件** だった（`split->22` は 3 件発生したが、機能保存分割のため `1 - mask[0]` の 2 細胞上限を維持した）。
  - **単細胞始祖での生存と最大 15 細胞体の系統内訳:** `unicell_param_plus_struct` は生存 1/5（`unicell_param_only` も 1/5）で、seed 1 は区間 118 で絶滅した一方、seed 3 が最大 15 細胞・最終 8 細胞（1 Agent, `buds=90`）で生存した。ただし `lineage.json` を遡ると、最終生存した `agent-000049`（第 4 世代）の祖先鎖はすべて未構造変異（隠れ 0・接続 9 本）であり、多細胞化自体は `node 22` の `identity → gaussian` パラメータ変異によるものだった（同 run 内の別系統では 12 回の構造変異・子孫 15 件が発生し、空間軌道に影響した）。
- **解釈（観察との分離）と限界:**
  - 構造変異が自律生態内で実際に発生・継承され、最終集団に残存すること（および `multicell_struct_only` seed 1 で単独で後期絶滅を回避する事例）は確認できた。一方、300 区間（最大世代 4〜6）・5 seed・`split=0.10, add=0.10` の一様候補選択では、18 入力・11 出力（候補辺 250 本以上）に対して `bud_gate` 等の特定出力へ有効な新規接続が当たりにくく、多細胞始祖の 2 細胞上限を破る形態革新や単細胞群の生存率改善には至っていない。
  - 増大のみの構造変異（削除なし）・交叉なし・全能 `birth_profile=0` 固定・手組始祖の下での観察であり、NEAT 種分化、より長期の世代数での形態革新、Interpreter / Profile 進化、OEE を実証しない。
- **成果物と検証:**
  - `outputs\structural_evolution_v1\summary.json`、`structural_comparison.png`、`structural_summary.png`、および全 25 run ディレクトリ（各 `metadata.json`, `metrics.csv/.npz`, `events.json`, `lineage.json`, `final_snapshot.json`）。実験時の HEAD は `d0951c5` で未コミットの実装を含む（対象ソース SHA-256 と環境は `summary.json` と各 `metadata.json` に記録）。
  - `tests\test_cppn_mutation.py`（4 件追加）、`tests\test_shared_lifecycle.py`（3 件追加、計 65 件）、`tests\test_structural_evolution.py`（新規 3 件）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **742 passed**（回帰なし）。

---

## 長期ブランチ第8診断: 死骸エネルギーの局所資源還元と環境改変

**状態:** 承認済み・実行済み（全 20 run + 20 独立再実行完走・完全一致）  
**問い:** 寿命死（`max_age=40`）と周期反転市松（`switch_interval=20`, `k=0.2`）を持つ共有有限環境において、死亡時の残存内部エネルギーの一定割合（`corpse_return_fraction=0.8`）を死亡位置の資源タイルへ局所還元する世界法則を opt-in 追加したとき、単細胞始祖・多細胞始祖それぞれの生存率、世代数、累計摂取、空間分布、および両型の生態差は還元なし対照（`0.0`）と比べてどう変化するか。  
**証拠レベル:** 複数 seed（5 seeds）での死骸還元（局所環境改変）機構の数値保存確認と生態応答比較（餓死時の構造バイオマス還元、排泄・土壌再生率変化、物質多様性、混在競争、OEE の証拠ではない）。

### 追加した死骸還元契約（opt-in・既存完全互換）

- **`DeathConfig.corpse_return_fraction: float = 0.0`:** `bool` 不可・有限実数 `[0.0, 1.0]` を検証。`SharedLifecycleWorld.__init__` で `corpse_return_fraction > 0.0` かつ `resource_config is None` は `ValueError` で拒否する。既定 `0.0` では `deposit_batch` を一切呼ばず既存全経路と完全互換。
- **順序不変の局所堆積（`_proportional_shares` / `ResourceGrid.deposit_batch`）:** 既存 `ResourceGrid.harvest` の比例配分＋`nextafter` ガード算術を `_proportional_shares(requests, limit)` へ共通抽出し、`deposit_batch` で共有する。死亡細胞群をタイル座標順・タイル内 `cell_id` 順で処理し、`after = min(capacity, before + sum(shares))`、実増分 `actual = after - before` により `0 <= amounts <= capacity` を厳密保証する。満杯タイルでの容量超過分およびグリッド外死亡分は散逸する。
- **更新順・収支保存則・独立クロスチェック:** 更新順は従来通り `Control` → `Physics` → `Intake` → `Bond Transfer` → `Metabolism` → `Death & Cleanup`（ここで還元） → `Spawn finalization` → `Regeneration` とし、満杯タイルでの超過分は `Regeneration` 前に散逸する。`_apply_deaths() -> tuple[float, float]` が `_cumulative_totals["death_energy_lost"]` と `["corpse_energy_returned"]` の双方を更新し、各 `cell_death` イベントに実還元量 `corpse_energy_returned`、`balance_history` に `corpse_energy_returned`、`snapshot()` に `corpse_return_fraction`、`ecology.py` の `METRIC_COLUMNS` に `corpse_energy_returned` / `cumulative_corpse_energy_returned` を追記した。資源収支式は `(resource_after - resource_before) == regenerated - intake + corpse_energy_returned` とし、区間・累計の誤差 $\le 10^{-8}$ および `sum(cell_death["corpse_energy_returned"]) == cumulative_balance["corpse_energy_returned"]` を検証する。

### 実験条件と実行結果（`outputs\corpse_recycling_v1`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.corpse_recycling --out-dir outputs\corpse_recycling_v1 --control-steps 300 --switch-interval 20 --max-age 40 --corpse-return-fraction 0.8 --seeds 0,1,2,3,4 --timeout-seconds 120`（再実行時は別の空の出力先を指定）。
- **共通条件:** 反転市松 `9×9`（`capacity=2.0`, `rich=0.9`, `poor=0.0`, `switch_interval=20`, `max_intake=1.5`, `initial_fill=1.0`）、`initial_energy=6.0`, `energy_max=6.0`, `k=0.2`, `m0=0.4`, `contraction_cost_rate=0.2`, `bud_cost=1.0`, `reproduce_cost=2.0`, `reproduce_min_energy=4.0`, `DeathConfig(kill_at_zero_energy=True, max_age=40, ...)`, `SeparationConfig(1.5, 0.8)`, `birth_profile=0`, `profile_one_reproduce_enabled=True`, `MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)`, `seeds=(0,1,2,3,4)`, `300` 制御区間, `max_cells=64`, `timeout_seconds=120.0`（運用保護のみ）。
- **技術的検証:** 全 20 run が `status=completed`（発散・タイムアウト 0 件）、全 20 run で独立再実行が完全一致（`all_replays_matched=True`）、保存誤差は資源 $\le 4.66\times 10^{-13}$・Cell エネルギー $\le 7.00\times 10^{-13}$（許容 `1e-8`）、`cell_death` 合計クロスチェック全件通過。

| 条件 | 始祖 / `f` | 生存 | 絶滅区間（5 seeds） | 平均累計摂取 | 平均死亡損失 | 平均死骸還元（実効効率） | 平均 `birth` / `bud` / `death` | 平均最大世代（最大） |
|---|---|---|---:|---:|---:|---:|---|---:|
| `unicell_no_corpse` | 単細胞 / `0.0` | **0/5** | 53, 61, 104, 52, 148 | 190.7 | 12.2 | 0.0（0.0%） | 21.8 / 1.4 / 24.2 | 4.60（6） |
| `unicell_corpse_return` | 単細胞 / `0.8` | **0/5** | 53, 61, 104, **54**, 148 | 191.5 | 12.2 | **5.8**（47.7%） | 21.8 / 1.4 / 24.2 | 4.60（6） |
| `multicell_no_corpse` | 多細胞 / `0.0` | **0/5** | 84, 173, 114, 89, 67 | 277.2 | 26.6 | 0.0（0.0%） | 7.6 / 12.2 / 20.8 | 2.60（3） |
| `multicell_corpse_return` | 多細胞 / `0.8` | **0/5** | 84, 173, 114, 89, 67 | **279.5** | 26.6 | **16.0**（60.2%） | 7.6 / **12.8** / 21.4 | 2.60（3） |

- **観察（事実）:**
  - **反転市松＋`max_age=40` 下での全滅:** 第 4 診断（`max_age=None`）で 5/5 生存した多細胞を含め、寿命死 `max_age=40` を課した本条件では全 4 条件・全 20 run が区間 52〜173 で絶滅した（生存 0/5 × 4）。
  - **局所資源在庫の増加と限定的な再摂取:** 死骸還元あり条件では、区間 40 の最初の寿命死以降、多細胞で平均 `16.0`（最大 `27.4`, 実効効率 `60.2%`）・単細胞で平均 `5.8`（最大 `9.0`, 実効効率 `47.7%`）が死亡位置の資源タイルへ還元され、グリッド総資源量が明確に上昇した（`corpse_comparison.png` 第 2・第 4 パネル）。多細胞では 3/5 seed（seed 1, 3, 4）で累計摂取が `+3.4〜+4.0` 増加して各 `+1` 回の追加 `bud` が起き、単細胞でも seed 1 (`+2.0`)・seed 3 (`+2.0`, 絶滅 `52→54`) で再摂取が起きたが、絶滅回避や世代数増加には至らなかった。
- **解釈（観察との分離）と限界:**
  - 死骸還元自体は厳密な保存則の下で機能し、死亡タイルの資源在庫を書き換えた。一方、(1) `f=0.8` による固定散逸 20% に加え、`capacity=2.0` 頭打ち（およびグリッド外死亡分）による `death_energy_lost` 比約 20〜32%（還元要求量の約 25〜40%）の超過散逸で計 40〜52% が散逸したこと、(2) `reproduce` 時の物理分離（`distance=1.5`）と自律移動手段の欠如により、子孫が親の死骸タイルへ移動して採餌できないこと、(3) 資源の空間拡散がないこと、の 3 点が重なり、局所還元だけでは `max_age=40`＋反転市松の絶滅を防げなかったと考えられる。
  - 残存内部エネルギーの 1 タイル局所還元のみを評価した結果であり、餓死時の構造バイオマス還元、空間拡散（Field）、土壌による再生率変化、能動移動との組み合わせ、より緩やかな寿命条件での効果は未検証である。
- **成果物と検証:**
  - `outputs\corpse_recycling_v1\summary.json`、`corpse_comparison.png`、`corpse_summary.png`、`final_spatial_snapshots.png`、および全 20 run ディレクトリ（各 `metadata.json`, `metrics.csv/.npz`, `events.json`, `lineage.json`, `final_snapshot.json`）。実験時の HEAD は `943ec8f` で未コミットの実装を含む（対象ソース SHA-256 と環境は `summary.json` と各 `metadata.json` に記録）。
  - `tests\test_shared_lifecycle.py`（3 件追加、計 68 件）および `tests\test_corpse_recycling.py`（新規 2 件）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **747 passed**（回帰なし）。

---

## 長期ブランチ第9診断: 資源グリッドの保存的 2D 拡散と死骸還元の相互作用

**状態:** 承認済み・実行済み（全 30 run + 30 独立再実行完走・完全一致）  
**問い:** 第 8 診断と同一の反転市松（`switch_interval=20`, `capacity=2.0`, `k=0.2`）＋寿命死（`max_age=40`）の共有有限環境において、`ResourceGrid` に 4 近傍の保存的 2D 拡散（`diffusion_rate=0.10`, 反射境界）を opt-in 追加したとき、(1) 拡散単体（`corpse=0.0`）および拡散×死骸還元（`corpse=0.8`）は多細胞・単細胞の生存率・絶滅区間・累計摂取・世代数をどう変えるか、(2) 拡散あり環境下で死骸還元の有無（`0.0` vs `0.8`）に再現可能な差が生じるか。  
**証拠レベル:** 複数 seed（5 seeds）での保存的 2D 拡散機構の数値保存確認と 2×2 要因による生態応答比較（土壌再生率の持続変化、多成分化学・排泄毒性、能動移動、混在競争、OEE の証拠ではない）。

### 追加した保存的 2D 拡散契約（opt-in・既存完全互換）

- **`ResourceGridConfig.diffusion_rate: float = 0.0`:** `bool` 不可・有限実数 `[0.0, 0.25]` を検証。既定 `0.0` では `diffuse()` は配列へ一切触れず `0.0` を返し既存全経路と完全互換。
- **保存的 4 近傍拡散（`ResourceGrid.diffuse()`）:** 反射（ゼロフラックス）境界条件で水平・垂直フラックスを同時更新し、有限性および `[-1e-12, capacity + 1e-12]` 逸脱を `ValueError` で明示検証したうえで、1-ULP の丸め端数のみを `[0.0, capacity]` へクリップしてインプレース（`self.amounts[...] = updated`）で書き戻す。戻り値は `bond_energy_transferred` 対称のグロス移動量 `sum(|fx|) + sum(|fy|)` であり、資源保存式には含めない。`1×1`・`1×N`・`M×1` でも安全動作する。
- **更新順・保存則・記録:** `Control` → `Physics` → `Intake` → `Bond Transfer` → `Metabolism` → `Death & Cleanup`（死骸還元） → `Spawn finalization` → `Regeneration` → **`Diffusion`**（`self._phase = "diffusion"`, `_check_deadline()`）。`resource_before` は `Intake` 前、`resource_after` は `Diffusion` 後に取得し、既存の資源保存式 `(resource_after - resource_before) == regenerated - intake + corpse_energy_returned`（誤差 $\le 10^{-8}$）が拡散の質量保存を毎区間自動検証する。`ResourceGrid.snapshot()` に `diffusion_rate`、`_cumulative_totals`・`balance_history` に `resource_diffused`、`ecology.py` の `METRIC_COLUMNS` に `resource_diffused` / `cumulative_resource_diffused` を追記した。

### 実験条件と実行結果（`outputs\resource_diffusion_v1`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.resource_diffusion --out-dir outputs\resource_diffusion_v1 --control-steps 300 --switch-interval 20 --max-age 40 --diffusion-rate 0.10 --corpse-return-fraction 0.8 --seeds 0,1,2,3,4 --timeout-seconds 120`（再実行時は別の空の出力先を指定）。
- **共通条件:** 第 8 診断と完全同一の反転市松 `9×9`（`capacity=2.0`, `rich=0.9`, `poor=0.0`, `switch_interval=20`, `max_intake=1.5`, `initial_fill=1.0`）、`initial_energy=6.0`, `energy_max=6.0`, `k=0.2`, `m0=0.4`, `DeathConfig(True, max_age=40, ...)`, `SeparationConfig(1.5, 0.8)`, `birth_profile=0`, `profile_one_reproduce_enabled=True`, `MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)`, `seeds=(0,1,2,3,4)`, `300` 制御区間, `max_cells=64`, `timeout_seconds=120.0`（運用保護のみ）。単細胞 `d=0.0` 対照は同一条件の第 8 診断（`outputs\corpse_recycling_v1`）を参照する。
- **技術的検証:** 全 30 run が `status=completed`（発散・タイムアウト 0 件）、全 30 run で独立再実行が完全一致（`all_replays_matched=True`）、保存誤差は資源 $\le 5.87\times 10^{-12}$・Cell エネルギー $\le 6.23\times 10^{-12}$（許容 `1e-8`）。`multicell_d0_c0` / `multicell_d0_c8` は第 8 診断の対応群と全 5 seed で一致した。

| 条件 | 始祖 / `d` / `f` | 生存 | 絶滅区間（5 seeds） | 平均最終 Agent / Cell | 平均累計摂取 | 平均死骸還元（実効効率） | 平均累計拡散量 | 平均 `birth` / `bud` | 平均最大世代（最大） |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| `multicell_d0_c0` | 多細胞 / `0.0` / `0.0` | **0/5** | 84, 173, 114, 89, 67 | 0.00 / 0.00 | 277.2 | 0.0（0.0%） | 0.0 | 7.6 / 12.2 | 2.60（3） |
| `multicell_d0_c8` | 多細胞 / `0.0` / `0.8` | **0/5** | 84, 173, 114, 89, 67 | 0.00 / 0.00 | 279.5 | 16.0（60.2%） | 0.0 | 7.6 / 12.8 | 2.60（3） |
| `multicell_d10_c0` | 多細胞 / `0.10` / `0.0` | **3/5** | 239, 87 | 21.20 / 34.20 | 4057.0 | 0.0（0.0%） | 1929.7 | 170.2 / 177.2 | 8.00（12） |
| `multicell_d10_c8` | 多細胞 / `0.10` / `0.8` | **4/5** | 87 | **22.00** / **36.00** | **4278.2** | **210.1**（38.3%） | 1998.3 | **179.8** / **197.0** | **9.60**（**16**） |
| `unicell_d10_c0` | 単細胞 / `0.10` / `0.0` | **1/5** | 67, 88, 158, 100 | 4.40 / 11.20 | 1642.2 | 0.0（0.0%） | 829.9 | 100.8 / 49.2 | 7.80（**18**） |
| `unicell_d10_c8` | 単細胞 / `0.10` / `0.8` | **1/5** | 67, **120**, 156, 100 | 7.00 / 11.00 | 1671.4 | 81.3（35.9%） | 798.2 | 121.6 / 27.2 | 8.00（**18**） |

- **観察（事実）:**
  - **保存的 2D 拡散の主効果（`d=0.0` → `d=0.10`）:** `max_age=40`＋反転市松で `d=0.0` は多細胞・単細胞とも 0/5 絶滅だったが、`d=0.10` を入れると多細胞は **3/5（`f=0.0`）・4/5（`f=0.8`）が生存**し、平均最終 Cell 数 `34.2〜36.0`（高密度で生存した seed 0, 1, 4 では `55〜63` 細胞・`35〜37` Agent と上限 64 細胞近傍まで繁栄し、`f=0.8` の seed 2 も最終 `3` 細胞・`2` Agent で絶滅を回避）、累計摂取は約 15 倍（`277〜280 → 4057〜4278`）、最大世代は `2.6 → 8.0〜9.6`（最大 16）へ急増した。単細胞も `0/5`（第 8 診断）から **1/5 生存**（seed 4 が変異により最大 20 細胞の枝分かれ結合体を含む最終 55〜56 細胞・第 18 世代まで継続）へ変化した。
  - **拡散×死骸還元の相乗効果（`d=0.10` における `f=0.0` vs `f=0.8`）:** `d=0.0` では死骸還元による生存率・絶滅区間差がなかった（0/5 vs 0/5）のに対し、`d=0.10` の多細胞では `f=0.8` により **(1)** seed 2 が区間 239 の絶滅を回避して生存率が **3/5 → 4/5** に向上、**(2)** 全 5 seed で累計摂取が上回り（平均 `4057.0 → 4278.2`、seed 4 では `7012.8 → 7599.4`）、**(3)** 平均最大世代が **`8.00 → 9.60`**（seed 4 で `9 → 16` 世代）、平均出生数が **`170.2 → 179.8`**、死骸還元量は平均 **`210.1`**（最大 `389.0`、第 8 診断の約 13 倍）となった。単細胞でも `d=0.10, f=0.8` では seed 1 の絶滅が `88 → 120` へ延長し、生存した seed 4 では出生数が `392 → 493`・最終 Agent 数が `22 → 35` へ増加した。
- **解釈（観察との分離）と限界:**
  - 2×2 要因対照により、生存率・個体数急増の最大の主因は「保存的 2D 拡散による富栄養→貧栄養タイルの空間緩和（`d=0.0 → 0.10`）」であることと、**拡散が存在して初めて死骸還元（`f=0.8`）が隣接タイル経由で子孫に回収され、絶滅回避（3/5→4/5）・摂取増・世代伸長（最大 12→16）として効く**ことの両方が分離確認された。なお、`d=0.10` で実効還元効率が `35.9〜38.3%`（`d=0.0` の `60.2%` より低下）となったのは、高密度・拡散下で死亡タイルが `capacity=2.0` に近い状態が多く、`f=0.8` 固定散逸 20% に加えて容量超過散逸が増えたためと整合する。
  - 単一スカラー資源の等方拡散のみの評価であり、土壌再生率の持続的変化、多成分化学・排泄毒性、能動移動、混在競争、OEE は実証しない。
- **成果物と検証:**
  - `outputs\resource_diffusion_v1\summary.json`、`diffusion_comparison.png`、`diffusion_summary.png`、`final_spatial_snapshots.png`、および全 30 run ディレクトリ（各 `metadata.json`, `metrics.csv/.npz`, `events.json`, `lineage.json`, `final_snapshot.json`）。実験時の HEAD は `e358c4c` で未コミットの実装を含む（対象ソース SHA-256 と環境は `summary.json` と各 `metadata.json` に記録）。
  - `tests\test_shared_lifecycle.py`（3 件追加、計 71 件）および `tests\test_resource_diffusion.py`（新規 2 件）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **752 passed**（回帰なし）。

---

## 長期ブランチ第10診断: 環境・エネルギーセンシング入力と走化性成長・進化

**状態:** 承認済み・実行済み（全 20 run + 20 独立再実行完走・完全一致）  
**問い:** 左右反転するマクロ資源勾配（`9×9`, 2D 拡散 `d=0.10`, 死骸還元 `f=0.8`, `max_age=40`, `switch_interval=40`）の共有有限環境において、`SharedLifecycleWorld` へ opt-in の 4 環境・内部入力（`[local_resource, grad_x, grad_y, normalized_energy]`, 計 22 入力）を追加したとき、(1) 手組走化性多細胞個体（勾配方向へ `bud`/`reproduce`）は同一ゲノムの環境入力遮断対照（入力 18..21 を `0.0` 固定）と比べて生存・資源摂取・空間分布に再現可能な差を生じるか、(2) 初期に環境入力が未接続な 22 入力始祖にパラメータ＋構造変異を与えたとき、環境入力（18..21）への新規接続が自律出現・継承されるか、また 18 入力の盲目対照と生態結果に差が出るか。  
**証拠レベル:** (1) 手組個体＋入力遮断介入による走化性成長・生殖の因果的機構実証、(2) 複数 seed（5 seeds）での 22 入力 vs 18 入力の自律進化比較（能動遊泳、通信、Interpreter 進化、OEE の証拠ではない）。

### 追加した環境センシング契約（opt-in・既存完全互換）

- **定数の一元定義（`simulation\shared_lifecycle.py`）:** `BASE_INPUT_SIZE = 18`, `SENSING_INPUT_IDS = (18, 19, 20, 21)`, `SENSING_INPUT_SIZE = 22`。
- **`ResourceGrid.sense_local(position) -> tuple[float, float, float]`:** 既存 `tile_index(position)` を再利用し（`harvest()` と完全一致、`ix` が `+x`・`iy` が `+y`）、グリッド外または `capacity <= 0` は `(0.0, 0.0, 0.0)`、グリッド内 `(iy, ix)` ではグリッド外隣接を実 `harvest` と整合する `0.0` として `local = amounts[iy, ix] / capacity`、中心差分 `grad_x = 0.5 * (r_right - r_left)`、`grad_y = 0.5 * (r_up - r_down)` を返す（グリッド端では内側向きの勾配が生じる）。
- **`LifecycleAgent` と `SharedLifecycleWorld(..., environment_sensing: bool = False, zero_environment_inputs: bool = False)`:** `LifecycleAgent` は `input_size in (18, 22)` かつ `output_size == 11` を許可（引数増なし、`inherit_offspring()` で継承）。`SharedLifecycleWorld.__init__` は `bool` 検証、`zero_environment_inputs=True` 単体拒否、`environment_sensing=True` かつ `resource_config is None` 拒否、`expected_inputs = 22 if environment_sensing else 18` を全始祖へ強制する。既定 `environment_sensing=False` では `sense_local` を一切呼ばず既存 18 要素配列をそのまま返す（完全互換）。`snapshot()` に `environment_sensing` / `zero_environment_inputs` を追記。
- **ガード付きセンシング接続集計（`experiments\shared_lifecycle\ecology.py`）:** 18 入力ゲノムでは ID `18..21` が出力ノード（`state[0..3]`）と衝突するため、`final_sensing_edge_agents` / `final_mean_sensing_edges` / `total_sensing_edge_births` は **`if environment_sensing:` で厳密ガード** し、`False` 時は常に `0` を返す。

### 実験条件と実行結果（`outputs\environment_sensing_v1`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.environment_sensing --out-dir outputs\environment_sensing_v1 --control-steps 300 --switch-interval 40 --seeds 0,1,2,3,4 --timeout-seconds 120`（再実行時は別の空の出力先を指定）。
- **共通条件:** 左右反転マクロ勾配 `9×9`（Phase 0: `ix < 4` が `0.9`, `ix == 4` が `0.45`, `ix > 4` が `0.0`；Phase 1 で左右反転、`switch_interval=40`, `capacity=2.0`, `diffusion_rate=0.10`, `max_intake=1.5`, `initial_fill=1.0`）、`initial_energy=6.0`, `energy_max=6.0`, `k=0.2`, `m0=0.4`, `DeathConfig(True, max_age=40, corpse_return_fraction=0.8)`, `SeparationConfig(1.5, 0.8)`, `birth_profile=0`, `profile_one_reproduce_enabled=True`, `seeds=(0,1,2,3,4)`, `300` 制御区間, `max_cells=64`, `timeout_seconds=120.0`（運用保護のみ）。変異あり 2 群は `MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)`＋`StructuralMutationConfig(0.10, 0.10, 6, 20, 1.0)`。
- **技術的検証:** 全 20 run が `status=completed`（発散・タイムアウト 0 件）、全 20 run で独立再実行が完全一致（`all_replays_matched=True`）、保存誤差は資源 $\le 3.88\times 10^{-12}$・Cell エネルギー $\le 1.77\times 10^{-12}$（許容 `1e-8`）。`blind_evolve` のセンシング接続集計は全 5 seed で厳密に `0`。

| 条件 | 設定概要 | 生存 | 平均最終 Agent / Cell | 平均累計摂取 | 平均 `birth` / `bud` | 平均最大世代（最大） | センシング辺出生 seed / 最終残存 Agent |
|---|---|---|---:|---:|---|---:|---|
| `handbuilt_chemotaxis` | 22入力手組走化性, 無変異 | **5/5** | **20.00** / **33.00** | **5085.6** | 195.0 / 195.0 | **15.00**（15） | — / 20.00（5/5） |
| `handbuilt_chemotaxis_ablated` | 同一22入力・環境入力0遮断, 無変異 | **0/5** | 0.00 / 0.00 | 225.6 | 13.0 / 7.0 | 4.00（4） | — / 0.00（0/5） |
| `sensing_evolve` | 22入力未接続始祖, パラメータ＋構造変異 | **1/5** | 3.40 / 6.00 | 1314.5 | 78.4 / 55.2 | 7.20（**16**） | **3/5**（平均1.40）/ **3.20**（1/5, 16/17） |
| `blind_evolve` | 18入力始祖, パラメータ＋構造変異 | **1/5** | 4.00 / 7.60 | 1297.5 | 72.4 / 68.6 | 6.20（12） | 0/5 / 0.00 |

- **観察（事実）:**
  - **走化性機構の因果的証明（`handbuilt_chemotaxis` vs `ablated`）:** 同一ゲノムで環境入力を遮断すると全 5 seed が区間 98 で絶滅（累計摂取 `225.6`）したのに対し、環境入力オンでは 300 区間生存・最終 20 Agent / 33 Cell・累計摂取 `5085.6`（約 22.5 倍）・第 15 世代まで富栄養側の左右反転を追跡し続けた（※無変異のため全 5 seed は同一の決定論的軌道）。
  - **自律進化でのセンシング接続獲得と系統拡大（`sensing_evolve` vs `blind_evolve`）:** 生存率は両群とも **1/5（seed 4 のみ生存）**、seed 0〜3 の絶滅区間もほぼ同じ（89, 134, 100, 173 vs 174）だった。一方、`sensing_evolve` では 3/5 seed（seed 1, 3, 4）で構造変異により入力 `18..21` への新規接続が出現し、特に生存した **seed 4** では計 5 件のセンシング辺追加が起きた。そのうち区間 199 に `agent-000164` が自律獲得した `add_connection(20 [grad_y] → 23 [state[1]], weight=+0.346)` は **60 子孫（クレード計 61 Agent）へ継承** され、区間 291 に 2 本目の `19 [grad_x] → 25 [state[3]]` を重ねた子孫 `agent-000278` を含め、最終生存 17 Agent のうち **16 Agent（94.1%、平均 1.00 本/Agent）** を占めた（`sensing_evolve` seed 4 は最大世代 `16`・`intake=4940.3`・`births=285`、対する `blind_evolve` seed 4 は最大世代 `12`・`intake=4858.2`・`births=262`・`max_ca=32`）。
- **解釈（観察との分離）と限界:**
  - 手組個体と入力遮断介入の比較により、22 入力の局所資源・勾配センシングが左右反転するマクロ勾配環境での生存・採餌に明確な因果効果を持つことが確認された。
  - 自律進化では、構造変異によって環境勾配入力が既存の中核状態ノード（`state[1]`）へ接続され 60 子孫へ継承・集団の 94% へ広がる具体例が観察された一方、5 seed 全体での生存率差（1/5 vs 1/5）はなく、獲得された `grad_y → state[1]` 接続単体の適応度寄与を遮断介入で分離検証したものではない。
  - 等方粘性物理（推進なし）の下での走化性成長・生殖の評価であり、推進物理（RFT / 二乗抗力）との統合、細胞間通信、Interpreter 進化、OEE は実証しない。
- **成果物と検証:**
  - `outputs\environment_sensing_v1\summary.json`、`sensing_comparison.png`、`sensing_summary.png`、`final_spatial_snapshots.png`、および全 20 run ディレクトリ（各 `metadata.json`, `metrics.csv/.npz`, `events.json`, `lineage.json`, `final_snapshot.json`）。実験時の HEAD は `1fe4c39` で未コミットの実装を含む（対象ソース SHA-256 と環境は `summary.json` と各 `metadata.json` に記録）。また、`--save-gif` / `--gif-only` により 4 条件同期 300 区間アニメーション（`outputs\environment_sensing_gif\environment_sensing_animation.gif`）を出力可能とした。
  - `tests\test_shared_lifecycle.py`（3 件追加、計 74 件）および `tests\test_environment_sensing.py`（新規 4 件、うち 1 件は GIF 生成 CLI 検証）。コア実装完了時の全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **764 passed**（回帰なし）、GIF 生成オプション追加後の関連テスト `tests\test_shared_lifecycle.py tests\test_environment_sensing.py` → **78 passed**。

---

## 長期ブランチ第11診断: 2D 媒質推進物理の共有生態系接続と遊泳採餌・進化比較

**状態:** 承認済み・実行済み（全 14 run + 14 独立再実行完走・完全一致、総実行時間 `71.81s`）  
**問い:** `simulation\physics\inertial.py` で検証済みの 2D 媒質推進抗力（`bond_normal_drag` RFT＋`quadratic_drag`）を `SharedLifecycleWorld` へ opt-in 接続したとき、(Part A・手組機構実証) 単一種細胞から 3 細胞鎖へ発生して純 CPPN の収縮波だけで駆動する個体は、等方粘性対照および `drive_off` 対照では到達不能な富栄養パッチへ自力遊泳で到達・採餌・生存できるか、(Part B・記述的進化比較) 第 10 診断の左右反転マクロ勾配＋22 入力センシング生態系に同じ推進物理を導入すると、等方粘性対照と比べて生存・移動・収縮駆動にどのような差が生じるか。  
**証拠レベル:** Part A は手組ゲノム＋対照介入・半刻み確認による「身体遊泳 → 採餌・生存」の因果的機構実証（進化獲得ではない；なお 1 次元直鎖のため実推進力は `quadratic_drag` 単独によるものであり、2D 屈曲体を要する RFT 駆動の遊泳採餌は未実証）。Part B は 5 seed の記述的比較（自発的な遊泳進化や OEE の証拠ではない）。

### 追加した世界法則・ハーネス契約（opt-in・既存完全互換）

- **`SharedLifecycleWorld(..., physics_config: InertialPhysicsConfig | None = None)`（`simulation\shared_lifecycle.py`）:**
  - `simulation\physics\inertial.py` の数式は一切変更しない。
  - `physics_config=None`（既定）は従来通り `replace(InertialPhysicsConfig(), dt=float(physics_dt), max_cells=self.max_cells)` を構築し、既存 P5-01〜P5-05・第 1〜10 診断と軌道・収支が完全一致する。
  - 明示指定時は `physics_dt in (0.01, 0.005)` と `max_cells` 検証の後に `isinstance(physics_config, InertialPhysicsConfig)`・`physics_config.dt == float(physics_dt)`・`physics_config.max_cells == self.max_cells` を厳密検証し、不一致は `ValueError` で明示拒否する（暗黙上書き禁止）。`_finish_spawn()`（`bud` 確定）と `_apply_deaths()` は既存の `config=self.physics_solver.config` 引き継ぎにより設定を保持し、`snapshot()["physics"]` へ記録する。
- **単一ソース引き回しと運動指標（`experiments\shared_lifecycle\ecology.py`）:**
  - `_execute_world` / `run_single_ecology` へ `physics_config`（型検証付き）と `drive_off` のみを追加し、`physics_dt = 0.01 if physics_config is None else physics_config.dt` で単一ソース化して本番・独立再実行・`metadata.json` の食い違いを防止した。
  - `METRIC_COLUMNS` 末尾へ 5 列（`mean_abs_contraction`, `mean_cell_x`, `mean_cell_y`, `max_cell_x`, `max_speed`）を追加（単一 $O(N)$ パス、絶滅時は 4 細胞集計が `0.0`・完全絶滅後区間は `max_speed=0.0`）。

### 実験条件と実行結果（`outputs\propulsion_ecology_v2`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.propulsion_ecology --out-dir outputs\propulsion_ecology_v2 --mechanism-steps 300 --evolution-steps 300 --switch-interval 40 --seeds 0,1,2,3,4 --timeout-seconds 120 --save-gif`（再実行時は別の空の出力先を指定）。
- **採用した安全遊泳媒質レジーム:** 最悪ケース共振矩形波（8 周期）を推進・等方双方で通過する `InertialPhysicsConfig(drag=0.8, spring_stiffness=15.0, repulsion_stiffness=150.0, max_strain=0.25, max_overlap=0.35, max_bond_ratio=2.2)` を共通基盤とし、推進条件のみ `bond_normal_drag=4.0, quadratic_drag=10.0`（等方対照は `0.0, 0.0`）。
- **技術的検証:** 全 14 run が `status=completed`（発散・タイムアウト 0 件）、全 14 run で独立再実行が完全一致（`all_replays_matched=True`）、総所要時間 `71.81s`（Part A 各 `0.19〜0.64s`、Part B 推進平均 `0.42s`・等方平均 `3.06s`）、保存誤差は資源 $\le 7.54\times 10^{-13}$・Cell エネルギー $\le 9.67\times 10^{-13}$（最大 `7.53e-13` / `9.66e-13`、許容 `1e-8`）。

#### Part A: 手組 3 細胞スイマー遊泳採餌テスト（`cell_size=0.9`, 富栄養 `ix >= 7` [`x >= 2.25`], `initial_fill=0.0`, `regen=0.6`, `d=0.0`, `k=0.2`, `reproduce` なし, 300 区間, 手組機構実証・非進化）

| 条件 | 設定 | 結果（絶滅区間） | 最終 Cell | 最終 COM x | 最大先端 x | 累計摂取 | 累計収縮費 | 所要時間 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `swimmer_propulsion` | 推進 (`RFT=4, quad=10` ※実推進は `quad`), `dt=0.01` | **生存**（—） | **3** | **+1.395** | **+2.455** | **57.8** | 2.18 | 0.39s |
| `swimmer_propulsion_half_dt` | 推進 (`RFT=4, quad=10` ※実推進は `quad`), `dt=0.005` | **生存**（—） | **3** | **+1.390** | **+2.451** | **57.8** | 2.18 | 0.64s |
| `swimmer_isotropic` | 等方 (`RFT=0, quad=0`), `dt=0.01` | **餓死**（t=171） | 0 | —（絶滅） | +2.141 | **0.0** | 1.23 | 0.19s |
| `swimmer_drive_off` | 推進物理 + `drive_off=True` | **餓死**（t=187） | 0 | —（絶滅） | +2.000 | **0.0** | **0.00** | 0.23s |

- **半刻み収束（`dt=0.01` vs `dt=0.005`）:** 両条件とも生存し、最終 COM x 差は `0.00491`（`1.3947` vs `1.3898`）、累計摂取は `57.8459` で一致した。

#### Part B: 自律進化比較（左右反転マクロ勾配 `T=40`, `cell_size=1.0`, `d=0.10`, `f=0.8`, `max_age=40`, 22 入力センシング, パラメータ＋構造変異, 5 seed × 300 区間, 記述的比較）

| 条件 | 生存 | 平均最終 Agent / Cell | 平均累計摂取 | 平均 `birth` / `bud` | 平均最大世代（最大） | 平均 `max_x` | 平均 `max_speed` | 平均 `|c|` | センシング辺出生 | 平均所要時間 |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `evolve_propulsion` | **0/5**（t=101–138） | 0.00 / 0.00 | 384.4 | 24.0 / 13.6 | 3.60（4） | 3.164 | **0.543** | 0.079 | 0.20 | 0.42s |
| `evolve_isotropic` | **1/5**（seed 4 生存） | 4.40 / 7.20 | 1440.3 | 92.2 / 67.2 | 6.60（15） | 4.257 | **1.057** | 0.080 | 1.20 | 3.06s |

- **観察（事実）:**
  - **Part A（身体遊泳の因果的証明）:** 単一種細胞から 3 細胞鎖（`A-B-C`）へ発生した同一 CPPN が、等方対照では生存中の重心は `COM x ≈ +1.0` に留まり `max_x = 2.141 < 2.25`・摂取 `0.0` で区間 171 に餓死、収縮費 `0.0` でエネルギー的に有利な `drive_off` 対照でも `max_x = 2.000`・摂取 `0.0` で区間 187 に餓死したのに対し、推進物理下では `x = 2.25` を自力遊泳で越えて（`max_x = 2.455`, `COM_x = +1.395`）富栄養タイルから `57.8` 摂取し、結合輸送で 3 細胞全体を維持して 300 区間生存した。なお Part A の 3 細胞鎖は x 軸上の厳密な 1 次元直鎖（$v_\perp = 0$）であるため、`bond_normal_drag=4.0` は安定ガードにのみ関与し、実推進力はすべて `quadratic_drag=10.0` が担っている。
  - **Part B（2 細胞始祖からの自律進化での制動効果）:** `evolve_propulsion` は全 5 seed が区間 101–138 で絶滅したのに対し、`evolve_isotropic` は seed 4 が生存（22 Agent / 36 Cell / 摂取 `5139.1` / 第 15 世代）した。`evolve_propulsion` では `max_speed` が `1.057 → 0.543` にほぼ半減し、空間到達 `max_x` も `4.257 → 3.164` に低下、5 seed 合計の `bud` `birth_overlap / born` 比が `1256/336 = 3.74`（等方）から `404/68 = 5.94`（推進）へ上昇した。
- **解釈（観察との分離）と限界:**
  - Part A は、`SharedLifecycleWorld` 内で「種細胞からの発生 → 身体の非対称収縮 → 媒質推進による能動移動 → 資源摂取・結合分配 → 生存」のループが外部スクリプトなしで閉じることを実証した（手組ゲノムの機構実証であり、遊泳の自発的進化ではなく、2D 屈曲体を要する RFT 駆動の遊泳採餌も未実証である）。
  - Part B の早期絶滅は、2 細胞対称始祖（`minimal_multicellular_sensing_founder_genome`）がまだ推進可能な 3 細胞以上の非対称遊泳体を獲得する前の段階で、強い二乗抗力（`quadratic_drag=10.0`）が子孫分離キック（`SeparationConfig(1.5, 0.8)`）や反発拡散を強く制動し、密集と富栄養反転への追従失敗を招いたためと整合する。推進物理の進化的活用を促すには、受動拡散を過度に阻害しない抗力比（例：RFT 主体＋低 `quadratic_drag`）や、多細胞体内協調（細胞間シグナル伝達）の検討が次の仮説候補となる。
- **成果物と検証:**
  - `outputs\propulsion_ecology_v2\summary.json`、`foraging_mechanism.png`、`evolution_comparison.png`、`final_spatial_snapshots.png`、`foraging_swim_animation.gif`、および全 14 run ディレクトリ。実験時の HEAD は `334cd6e` で未コミットの実装を含む（対象ソース SHA-256 と実行時間は `summary.json` と各 `metadata.json` に記録）。
  - `tests\test_shared_lifecycle.py`（3 件追加、計 77 件）および `tests\test_propulsion_ecology.py`（新規 3 件）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **771 passed**（回帰なし）。

---

## 長期ブランチ第12診断: 結合介在の細胞間シグナル伝達（26 入力）と体細胞→生殖細胞リレー・進化比較

**状態:** 承認済み・実行済み（全 20 run + 20 独立再実行完走・完全一致、総実行時間 `201.62s`）  
**問い:** `SharedLifecycleWorld` へ opt-in の結合介在シグナル入力（`bond_signaling=True`, 既存 4 結合スロットごとの `tanh(other.state[2])`、計 26 入力・出力 11 不変）と遮断介入（`zero_bond_signals=True`）を追加したとき、(Part A・手組機構実証) 生殖不可の体細胞（`Profile 1`）が検知した資源勾配 `grad_x` を `state[2]` 経由で結合先の生殖細胞（`Profile 0`）へ伝え、生殖細胞が直接 `grad_x` を読まずに `nbr_signal[0]` だけで繁殖方向を操舵する個体群は、同一ゲノムのシグナル遮断対照と比べて生存・採餌・世代数に再現可能な因果差を生じるか、(Part B・記述的進化比較) 初期未接続の 26 入力始祖にパラメータ＋構造変異を与えたとき、シグナル入力（`22..25`）への新規接続や送信チャネル（`node 28 = state[2]`）への書き込み接続が自律出現・継承されるか、また 22 入力対照（`bond_signaling=False`）と生態結果に差が出るか。  
**証拠レベル:** Part A は手組ゲノム＋シグナル遮断介入による多細胞体内リレーの因果的機構実証（進化獲得ではない）。Part B は 5 seed の記述的比較（細胞間通信の自発的進化・OEE の証拠ではなく、また `n=5` で差がないこともシグナル無効の証明ではない）。

### 追加した結合シグナル契約（opt-in・既存完全互換）

- **定数と入力幅の一元化（`simulation\shared_lifecycle.py`）:** `SIGNAL_INPUT_IDS = (22, 23, 24, 25)`、`SIGNAL_INPUT_SIZE = 26`、`SUPPORTED_INPUT_SIZES = (18, 22, 26)`、および `_expected_input_size(environment_sensing, bond_signaling)` を定義し、`LifecycleAgent` は `18, 22, 26` 入力・11 出力を許可する。
- **`SharedLifecycleWorld(..., bond_signaling: bool = False, zero_bond_signals: bool = False)`:**
  - `bool` 検証、`zero_bond_signals=True` は `bond_signaling=True` 必須、`bond_signaling=True` は `environment_sensing=True` 必須（入力幅 `18 / 22 / 26` と機能が一意対応し `SIGNAL_INPUT_IDS` が不変）、全始祖（`genome`・`second_genome`）に入力幅一致を強制する。
  - `inputs_for(cell_id)`: 既定 `bond_signaling=False` では追加割当なしで即時 return（18 / 22 入力完全互換）。`bond_signaling=True` では既存 `neighbors` ループ（二次タイブレーク `other.birth_order` 付き決定論順）内で `relative`・`mask` と同一スロットに `math.tanh(float(other.state[2]))` を格納する（`zero_bond_signals=True` 時は長さ 26 のまま末尾 4 要素を `0.0` 固定）。
  - **2 フェーズ同期・身体境界・有界性:** `World.step()` と `_LifecycleCell.act()` が全 Cell 評価後に一括で `next_state -> state` をコミットするため、追加バッファなしで前区間コミット済み状態のみを参照する完全な順序不変・同時更新となる。`PhysicalBond` は `_validate_state()` で同 Agent 内に閉じているため他 Agent への漏洩はなく、`tanh` によりフィードバック発散も防止される。`snapshot()` に `bond_signaling` / `zero_bond_signals` を追記。
- **単一 kwargs 引き回しとガード付き集計（`experiments\shared_lifecycle\ecology.py`）:**
  - `run_single_ecology` 内で共通の `exec_kwargs` を構築して本番と独立再実行へ同一引数で渡し、22 入力ゲノムの出力ノード `22..25`（`state[0..3]`）との ID 衝突を防ぐため `final_signaling_edge_agents` / `final_mean_signaling_edges` / `total_signaling_edge_births` を **`if bond_signaling:` で厳密ガード** し末尾で 1 回のみ集計する（`False` 時は常に `0`）。

### 実験条件と実行結果（`outputs\bond_signaling_v2`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.bond_signaling --out-dir outputs\bond_signaling_v2 --control-steps 300 --switch-interval 40 --seeds 0,1,2,3,4 --timeout-seconds 120 --save-gif`（再実行時は別の空の出力先を指定）。
- **共通環境:** 第 10 診断と同一の左右反転マクロ勾配（`9×9, T=40, rich=0.9, poor=0.0, capacity=2.0, d=0.10, f=0.8, max_age=40, initial_energy=6.0, energy_max=6.0, m0=0.4, k=0.2, SeparationConfig(1.5, 0.8), 300` 区間, `max_cells=64`, 1 run 上限 `timeout_seconds=120.0`）。Part A は `birth_profile=1, profile_one_reproduce_enabled=False`・無変異、Part B は `birth_profile=0, profile_one_reproduce_enabled=True`・`MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)`＋`StructuralMutationConfig(0.10, 0.10, 6, 20, 1.0)`。
- **技術的検証:** 全 20 run が `status=completed`（発散・タイムアウト 0 件）、全 20 run で独立再実行が完全一致（`all_replays_matched=True`）、総所要時間 `201.62s`、保存誤差は資源 $\le 1.71\times 10^{-12}$・Cell エネルギー $\le 5.83\times 10^{-12}$（最大 `1.705e-12` / `5.826e-12`、許容 `1e-8`）。`no_signaling_evolve`（22 入力）のシグナル接続集計は全 5 seed 厳密に `0` であり、第 10 診断の `sensing_evolve` と全 5 seed で結果完全一致。

| 条件 | 設定概要 | 生存 | 平均最終 Agent / Cell | 平均累計摂取 | 平均 `birth` / `bud` | 平均最大世代（最大） | センシング辺出生 / 最終 Agent | シグナル辺出生 / 最終 Agent | 平均時間 |
|---|---|---|---:|---:|---|---:|---|---|---:|
| `relay_signaling_on` | Part A 手組リレー ON（26入力, `bp=1`, P1不妊, 無変異） | **5/5** | **9.00** / **17.00** | **2553.0** | 78.0 / 90.0 | **14.00**（14） | 0.00 / 9.00 | 0.00 / **9.00**（5/5） | 3.88s |
| `relay_signaling_ablated` | Part A 同一ゲノム・結合シグナル 0 遮断（`zero_bond_signals=True`） | **0/5**（t=218） | 0.00 / 0.00 | 1093.8 | 38.0 / 44.0 | 6.00（6） | 0.00 / 0.00 | 0.00 / 0.00（0/5） | 1.59s |
| `signaling_evolve` | Part B 26入力未接続始祖, パラメータ＋構造変異 | **1/5**（seed 4） | 2.60 / 6.00 | 1276.8 | 68.2 / 67.4 | 6.00（11） | 0.40 / 0.00 | **1.40**（3/5）/ 0.00（0/5） | 2.78s |
| `no_signaling_evolve` | Part B 22入力未接続始祖, パラメータ＋構造変異 | **1/5**（seed 4） | 3.40 / 6.00 | 1314.5 | 78.4 / 55.2 | 7.20（16） | 1.40 / 3.20 | 0.00（0/5）/ 0.00（0/5） | 2.76s |

- **観察（事実）:**
  - **Part A（体細胞→生殖細胞リレーの因果的証明）:** 全 run で `profile1_agent_births == 0`（体細胞は一切生殖せず）。直接の `grad_x → reproduce_dx` 経路を持たない同一 26 入力ゲノムにおいて、結合シグナル ON では 300 区間生存・最終 9 Agent / 17 Cell・累計摂取 `2553.0`・第 14 世代まで反転勾配を追跡したのに対し、結合シグナルのみ 0 遮断すると区間 218 で絶滅（累計摂取 `1093.8`、第 6 世代）した（※無変異のため全 5 seed は同一の決定論的軌道）。
  - **Part B（自律進化での送受信辺出現と非定着）:** 生存率は両群とも **1/5（seed 4 のみ生存）** で、`signaling_evolve` seed 4 は最終 13 Agent / 30 Cell（平均 `2.31` Cell/Agent）・摂取 `4754.5`・第 11 世代、`no_signaling_evolve` seed 4 は最終 17 Agent / 30 Cell・摂取 `4940.3`・第 16 世代だった。`signaling_evolve` では 3/5 seed（seed 1, 3, 4）でシグナル受信辺（`inputs 22..25`）の追加が計 7 件（seed 4 で 5 件）、送信チャネル `node 28 (state[2])` への書き込み辺追加が計 4 件出現したが、最終生存個体（t=300）には残らなかった。
- **解釈（観察との分離）と限界:**
  - Part A は、生殖細胞（`Profile 0`）と不妊体細胞（`Profile 1`）の間で `PhysicalBond` 越しの状態伝達が環境応答と生存に因果的効果を持つことを示した（手組機構実証であり、細胞間通信の自律進化ではない）。
  - Part B で受信辺が最終残存しなかった点は、未接続始祖の送信チャネル `state[2]`（`node 28`）が初期値 `0.0` で無音であり、同一系統内に「送信側書き込み辺（`→ node 28`）」と「受信側読み取り辺（`inputs 22..25 →`）」の 2 段階変異が揃うまで選択圧が掛からない**送受信共進化ボトルネック**と整合する。また 26 入力と 22 入力では `add_connection` の候補辺プール数が異なる（26 vs 22 入力）点、および `n=5` の記述的比較である点に留意が必要である。
- **成果物と検証:**
  - `outputs\bond_signaling_v2\summary.json`、`signaling_comparison.png`、`signaling_summary.png`、`final_spatial_snapshots.png`、`bond_signaling_animation.gif`、および全 20 run ディレクトリ。実験時の HEAD は `8f44a76` で未コミットの実装を含む（対象ソース SHA-256 と実行時間は `summary.json` と各 `metadata.json` に記録）。
  - `tests\test_shared_lifecycle.py`（3 件追加、計 80 件）および `tests\test_bond_signaling.py`（新規 4 件）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **778 passed**（回帰なし）。

---

## 長期ブランチ第13診断: 環境改変 — 動的土壌肥沃度とニッチ構築

**状態:** 承認済み・実行済み（全 14 run + 14 独立再実行完走・完全一致、総実行時間 `134.37s`）  
**問い:** `ResourceGrid` へ opt-in の動的土壌肥沃度（`SoilFertilityConfig`：採取による土壌疲弊・死亡 Cell の構造バイオマスによる堆肥化・再生量 `base_regen * fertility` 連動・基底への緩やかな回帰）を導入したとき、(Part A・手組 2×2 生態因果比較) 同一の初期実効再生率（`0.10`）から始めた貧栄養環境において、正のニッチ構築（`humus_only`）・負のニッチ構築（`depletion_only`）・両者の併用（`humus_plus_depletion`）は静的土壌対照（`static_soil`）と比べて土壌空間分布・個体数・資源摂取・世代交代にどのような因果差を生じるか、(Part B・記述的進化比較) 初期実効再生率 `0.25` の辺境環境で 22 入力センシング＋パラメータ＆構造変異を与えたとき、動的土壌群（`evolve_dynamic_soil`）と静的土壌群（`evolve_static_soil`）で生態・系統結果にどのような差が生じるか。  
**証拠レベル:** Part A は手組走化性ゲノムによる生態的環境改変（niche construction）の 2×2 因果実証（環境改変行動の進化的獲得ではない）。Part B は 5 seed の記述的比較（進化したニッチ構築戦略や OEE の証拠ではない）。

### 追加した動的土壌肥沃度契約（opt-in・既存完全互換）

- **`SoilFertilityConfig` と `ResourceGridConfig.soil_fertility`（`simulation\shared_lifecycle.py`）:**
  - `SoilFertilityConfig(initial_fertility=1.0, baseline_fertility=1.0, min_fertility=0.0, max_fertility=2.0, corpse_fertility_gain=0.0, harvest_depletion_rate=0.0, relaxation_rate=0.0)`。全項目に有限・非負・範囲検証（`0 <= min <= initial/baseline <= max`, `max > 0`, `0 <= relaxation_rate <= 1`）を適用。既定 `min_fertility=0.0` は局所完全枯渇を許容し、本診断 Part A/B では `min_fertility=0.10` を指定した。
  - 既定 `ResourceGridConfig(soil_fertility=None)` では `self.fertility = None`・`fertility_stats() -> (1.0, 1.0, 1.0)`（配列走査なし）・`regenerate()` は従来の `np.minimum(self.amounts + regen_array, ...)` 経路をそのまま実行し完全互換を維持。
- **1 制御区間内の決定論・順序不変更新順:**
  1. `intake`（`ResourceGrid.harvest()`）: 順序不変に算出したタイル総採取量 `tile_taken` に対し、タイル単位 1 回のスカラー更新 `fertility[iy, ix] = max(min_f, f - harvest_depletion_rate * tile_taken)` を適用。
  2. `death`（`_apply_deaths()` → `ResourceGrid.enrich_soil_batch()`）: `deposit_batch` 直後・Cell 削除前に、死亡 Cell 全員（餓死・寿命死とも；固定構造質量 `mass=1.0` に対応し `corpse_return_fraction == 0` でも独立動作）の位置から重複 `cell_id` を拒否・グリッド外を無視し、タイルごとの死亡数 `count * corpse_fertility_gain` を合算して `max_fertility` で 1 回クリップする。
  3. `regeneration`（`ResourceGrid.regenerate()`）: キャッシュ済み `_regen_array` / `_regen_arrays` を一切変更せずローカル配列 `effective_regen = regen_array * self.fertility` で資源を再生し厳密な増分 `regenerated = sum(amounts - before)` を返却した**後**に、`fertility` を基底へインプレース回帰（`f + relaxation_rate * (baseline - f)` を `[min_f, max_f]` クリップ）する。肥沃度自体は非保存の生態状態場であり、資源質量保存則（$\le 10^{-8}$）は不変。
  - `validate()` は `fertility` の形状・有限性・境界を検証し、`snapshot()` は `"soil_fertility_config"` と `"fertility"` を保存する。
- **生態系集計（`experiments\shared_lifecycle\ecology.py`）:** `METRIC_COLUMNS` 末尾へ `mean_fertility`, `max_fertility`, `min_fertility`（`ResourceGrid.fertility_stats()` を再利用）を追加し、返却レコードへ `soil_fertility_enabled`, `final_mean_fertility`, `final_max_fertility`, `final_min_fertility`, `peak_max_fertility_observed`, `lowest_min_fertility_observed` を追加。

### 実験条件と実行結果（`outputs\soil_fertility_v1`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.soil_fertility --out-dir outputs\soil_fertility_v1 --part-a-steps 300 --part-b-steps 300 --seeds 0,1,2,3,4 --timeout-seconds 120 --save-gif`（再実行時は別の空の出力先を指定）。
- **共通設定:** `9×9, cell_size=1.0, capacity=2.0, max_intake=1.5, initial_fill=1.0, diffusion_rate=0.10, bond_energy_transfer_rate=0.2, m0=0.4, max_age=40, corpse_return_fraction=0.8, SeparationConfig(1.5, 0.8), 300` 区間, `max_cells=64`, 1 run 上限 `timeout_seconds=120.0`。
  - **Part A（4 条件 × seed 0, 手組 `chemotaxis_multicellular_genome`, 無変異, 初期実効再生率 `0.10` で統一）:** `static_soil`（`regen=0.10, None`）vs 動的 3 条件（`base_regen=0.50 × init=base=0.20`, `min=0.10, max=2.0, rel=0.005`, 2×2 因子 `gain∈{0, 0.60}` × `depl∈{0, 0.08}`）。
  - **Part B（2 条件 × 5 seed `0..4`, `minimal_multicellular_sensing_founder_genome`, パラメータ＋構造変異, 初期実効再生率 `0.25` で統一）:** `evolve_static_soil`（`regen=0.25, None`）vs `evolve_dynamic_soil`（`base_regen=0.50 × init=base=0.50`, `min=0.10, max=2.0, gain=0.60, depl=0.04, rel=0.005`）。
- **技術的検証:** 全 14 run が `status=completed`（発散・タイムアウト 0 件）、全 14 run で独立再実行が完全一致（`all_replays_matched=True`）、総所要時間 `134.37s`、保存誤差は資源 $\le 2.29\times 10^{-12}$・Cell エネルギー $\le 2.17\times 10^{-12}$（最大 `2.288e-12` / `2.167e-12`、許容 `1e-8`）。

#### Part A: 手組走化性個体による 2×2 土壌ニッチ構築比較（seed 0, 初期実効再生率 `0.10`, 機構実証・非進化）

| 条件 | 土壌設定（`gain` / `depl`） | 生存 | 最終 Agent / Cell | 累計摂取 | 累計再生 | `birth` / `bud` | 最大世代 | 最終平均肥沃度（期間最低 / 期間最高） | 時間 |
|---|---|---|---:|---:|---:|---|---:|---|---:|
| `static_soil` | 静的対照（`regen=0.10`） | 1/1 | 9 / 17 | 1940.3 | 1753.6 | 34 / 80 | 6 | 0.20 相当（固定） | 1.70s |
| `humus_only` | 正のみ（`+0.60` / `0.00`） | 1/1 | **34 / 48** | **5431.7** | **5124.4** | **138 / 160** | **12** | **1.153**（0.200 / **1.991**） | 10.20s |
| `depletion_only` | 負のみ（`0.00` / `-0.08`） | 1/1 | 4 / 6 | **980.8** | 893.3 | 19 / 37 | 6 | **0.168**（0.101 / 0.200） | 0.87s |
| `humus_plus_depletion` | 正＋負モザイク（`+0.60` / `-0.08`） | 1/1 | **11 / 22** | 1386.6 | 1240.9 | 33 / 53 | **8** | 0.274（**0.101** / **1.206**） | 1.29s |

#### Part B: 自律進化比較（22 入力センシング＋パラメータ＆構造変異, 5 seed × 300 区間, 初期実効再生率 `0.25`, 記述的比較）

| 条件 | 生存 | 平均最終 Agent / Cell | 平均累計摂取 | 平均累計再生 | 平均 `birth` / `bud` | 平均最大世代（最大） | 平均最終肥沃度（期間最低 / 期間最高） | センシング辺出生 | 平均時間 |
|---|---|---|---:|---:|---|---:|---|---:|---:|
| `evolve_dynamic_soil` | **1/5**（seed 1） | 1.20 / 2.20 | 718.1 | 670.1 | 20.2 / 33.0 | 4.60（9） | 0.510（0.102 / 1.200） | 0.20 | 0.65s |
| `evolve_static_soil` | **3/5**（seed 1, 3, 4） | 11.20 / 18.60 | 2025.0 | 1873.7 | 61.8 / 100.0 | 7.40（12） | 0.50 相当（固定） | 0.40 | 3.38s |

- **観察（事実）:**
  - **Part A（正負ニッチ構築の明確な分離）:** 初期実効再生率 `0.10` の同一環境から、`humus_only` は祖先世代の死骸堆積により土壌平均肥沃度を `0.20 → 1.153`（最高 `1.991`）へ押し上げ、静的対照と比べて最終 Agent 数 **3.8 倍**（`34` vs `9`）・累計摂取 **2.8 倍**（`5431.7` vs `1940.3`）・最大世代 **2 倍**（`12` vs `6`）に達した。逆に `depletion_only` は土壌を `0.168`（最低 `0.101`）へ疲弊させ累計摂取を半減（`980.8`）させた。併用 `humus_plus_depletion` は疲弊タイル（`0.101`）と肥沃オアシス（`1.206`）が混在する空間モザイクを形成し、静的対照より高い最終個体数（`11 / 22`）と世代交代（`8` vs `6`）を示した。
  - **Part B（辺境進化での土壌疲弊と局所延命の対照）:** `evolve_static_soil` は 3/5 生存（seed 1, 3, 4）だったのに対し、`evolve_dynamic_soil` は 1/5 生存（seed 1：`6 Agent / 11 Cell / 摂取 1468.5 / 9 世代 / 期間 f=0.10..1.34`）だった。一方、静的土壌で早期絶滅した seed 0・2 では、動的土壌側で期間最高肥沃度 `1.12〜1.30` を記録し、絶滅区間・累計摂取とも静的対照を上回った（seed 0: `t=236 / 697.6` vs `t=148 / 393.9`、seed 2: `t=178 / 578.7` vs `t=155 / 324.8`）。
- **解釈（観察との分離）と限界:**
  - Part A は、生物の死亡と採取がタイルの将来再生率を書き換えることで、環境自体に世代を超えた空間記憶（肥沃オアシスと疲弊跡のモザイク）が生じることを直接確認した（手組走化性個体による生態実証であり、環境改変戦略の進化的獲得ではない）。
  - Part B では `humus`・`depletion`・変異が同時に作用しており単一要因の因果分離は行っていないが、全体生存率が静的土壌を下回った点は走化性未獲得な始祖の定住による局所疲弊（最低 `0.10`）と、また seed 0・2 での絶滅遅延は死骸肥沃化による局所資源底上げと整合する（`n=5` の記述的比較）。
  - 本実装はスカラー土壌肥沃度であり、複数元素の物質循環・化学反応・土壌拡散は含まない。
- **成果物と検証:**
  - `outputs\soil_fertility_v1\summary.json`、`soil_niche_comparison.png`、`soil_evolution_comparison.png`、`final_soil_snapshots.png`、`soil_niche_animation.gif`、および全 14 run ディレクトリ。実験時の HEAD は `ada16c1` で未コミットの実装を含む（対象ソース SHA-256 と実行時間は `summary.json` と各 `metadata.json` に記録）。
  - `tests\test_shared_lifecycle.py`（3 件追加、計 83 件）および `tests\test_soil_fertility.py`（新規 3 件）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **784 passed**（回帰なし）。

---

## 長期ブランチ第14診断: 長期アリーナでの自律センシング進化ボトルネック切り分けと獲得ゲノムの自動遮断因果検定

**状態:** 承認済み・実行済み（Stage 1 15 run＋Stage 2 34 run の計 49 run＋49 独立再実行完走・完全一致、総実行時間 `1121.34s`）  
**問い:** `simulation/` コアを変更せず、長期・中間勾配アリーナ（`9×9, rich=1.1, poor=0.15, switch_interval=50, 600` 区間）で (Stage 1) 3 群（`long_unconnected` 22 入力未接続・`add_prob=0.25`／`long_zero_wired` 22 入力・4 勾配辺を初期重み `0.0` で配置／`long_blind` 18 入力対照、各 5 seed）を比較し、(Stage 2) 完了・生存した全進化 run の代表ゲノムを種細胞から無変異で再発生させて World レベルの環境入力遮断（`zero_environment_inputs=True`）を行うことで、自律進化した系統の挙動を **「適応的センシング獲得（`adaptive_sensing`）」「中立ヒッチハイク（`neutral_hitchhiking`）」「有害センシング（`deleterious_sensing`）」「盲目戦略の進化（`blind_adaptation_gain`）」** へ因果分離し、センシング進化の律速要因（構造探索の疎性 vs 9×9 盤面での盲目形態進化優位）を特定できるか。  
**証拠レベル:** Stage 1 は 3 群×5 seed の長期自律進化比較、Stage 2 は進化獲得ゲノム単体の種細胞再発生＋入力遮断介入による因果検定（OEE や一般的適応保証の証拠ではない）。

### 追加した監査・実験契約（`simulation/` 無変更・既存完全互換）

- **`run_single_ecology(..., save_final_genomes: bool = False)`（`experiments\shared_lifecycle\ecology.py`）:** 既定 `False` は従来出力と完全同一。`True` 時のみ `final_genomes.json`（生存 Agent を `agent_order` 昇順に `id`, `agent_order`, `generation`, `cell_count`, `genome_hash`, `genome` で保存）を出力し、`metadata.json` のキー構成は不変。
- **3 群始祖と Stage 2 自動遮断因果検定（`experiments\shared_lifecycle\evolved_sensing_audit.py`）:**
  - `zero_wired_sensing_founder_genome()`: `minimal_multicellular_sensing_founder_genome()` から 4 本のゼロ重み勾配辺 `(19→27, 20→28, 19→31, 20→32, w=0.0)` のみを追加（無変異時は 18/22 入力未接続始祖と 12 区間ビット完全一致）。
  - `select_representative_evolved_genomes()`: `final_genomes.json` のみを `CPPNGenome.from_dict()` で復元し、`genome_hash` 生存数降順 → `max_generation` 降順 → `total_cells` 降順 → `min_agent_order` 昇順で `dominant`（および非ゼロセンシング辺がない場合に限り `top_sensing`、1 seed 最大 2 系統）を決定論抽出。
  - `classify_ablation_outcome()`: `zero_environment_inputs=True`（直接辺・隠れノード経由多段経路を一括遮断）を用い、`EvolvedSensingAuditConfig` の明示閾値（`ablation_rel_threshold=0.10`, `ablation_abs_threshold=50.0`）により `assay_failed` / `no_active_sensing_edges` / `adaptive_sensing` / `deleterious_sensing` / `neutral_hitchhiking` の 5 値へ分類し、別途 `blind_adaptation_gain = ablated_intake - founder_intake` を記録。

### 実験条件と実行結果（`outputs\evolved_sensing_audit_v1`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.evolved_sensing_audit --out-dir outputs\evolved_sensing_audit_v1 --evolution-steps 600 --assay-steps 300 --switch-interval 50 --seeds 0,1,2,3,4 --timeout-seconds 180`（再実行時は別の空の出力先を指定）。
- **技術的検証:** 全 49 run（Stage 1: 15 本＋Stage 2: 34 本）が `status=completed`（発散・タイムアウト 0 件）、全 49 run で独立再実行が完全一致（`all_replays_matched=True`）、総所要時間 `1121.34s`、Stage 1＋ベースライン保存誤差は資源 $\le 1.24\times 10^{-11}$・Cell エネルギー $\le 1.53\times 10^{-11}$（許容 `1e-8`）。

#### Stage 1: 3 群×5 seed 長期自律進化（`9×9, rich=1.1, poor=0.15, T=50, 600` 区間, `add_prob=0.25`）

| 条件 | 始祖 | 生存 | 平均最終 Agent / Cell | 平均累計摂取 | 平均 `birth` | 平均最大世代（最大） | 平均センシング辺出生 / 最終 Agent | 平均時間 |
|---|---|---|---:|---:|---:|---:|---|---:|
| `long_unconnected` | 22入力未接続 | **2/5**（s0, s4） | 9.80 / 20.60 | 5894.1 | 298.6 | 11.80（**22**） | 9.60 / 6.80 | 14.8s |
| `long_zero_wired` | 22入力ゼロ重み4辺 | **3/5**（s0, s1, s4） | 15.20 / 25.60 | 8404.2 | **429.4** | **13.00**（21） | 11.60 / 15.20※ | 18.7s |
| `long_blind` | 18入力盲目対照 | **4/5**（s0, s1, s3, s4） | **15.20 / 39.60** | **11172.1** | 414.6 | 12.60（18） | 0.00 / 0.00 | 28.3s |

※ `long_zero_wired` の `final_sensing_edge_agents`（`15.20`）は重み `0.0` の初期辺を含むため、構造上 `final_active_agents` と常に一致する。

#### Stage 2: 全 10 生存代表ゲノム（20 assay）の自動遮断因果検定（無変異 300 区間再発生；始祖ベースラインは `trained`: 生存・摂取 `1747.8`、`harsh`: t=102 絶滅・摂取 `226.3`）

| 系統（条件 / seed / 役割） | 検定環境 | 分類結果 | ON 摂取（生存） | 遮断 OFF 摂取（生存） | 差（ON−OFF） | 盲目進化利得（OFF−始祖） | 非ゼロセンシング辺・実ゲノム注記 |
|---|---|---|---:|---:|---:|---:|---|
| `long_zero_wired` s4 `dominant` | `harsh` | **`adaptive_sensing`** | **3100.2**（生存） | 1094.4（t=116 絶滅） | **+2005.8** | +868.1 | `(19→27,+0.19),(20→28,+0.21),(19→31,-0.02),(20→33,+1.0→32,+0.008)`；`bud=0` 単細胞株 |
| `long_zero_wired` s4 `dominant` | `trained` | `neutral_hitchhiking` | 6487.3（生存） | 6359.5（生存） | +127.7 | +4611.7 | 同上 |
| `long_zero_wired` s1 `dominant` | `harsh` | `deleterious_sensing` | 1690.6（t=187 絶滅） | 3581.9（生存） | −1891.3 | +3355.6 | `(18→25,-0.76),(19→27,+0.10),(20→28,-0.17)` 等 |
| `long_zero_wired` s1 `dominant` | `trained` | `neutral_hitchhiking` | 4796.0（生存） | 4703.8（生存） | +92.2 | +2956.0 | 同上 |
| `long_zero_wired` s0 `dominant` | `trained` / `harsh` | `neutral_hitchhiking` (×2) | 429.0 / 298.9（絶滅） | 437.5 / 298.1（絶滅） | −8.4 / +0.8 | −1310.3 / +71.7 | `(19→31,+0.35)` 等 |
| `long_unconnected` s0 `dominant` | `trained` / `harsh` | `deleterious_sensing` (×2) | 4139.7 / 2371.7（生存） | 5151.8 / 3473.4（生存） | −1012.1 / −1101.7 | +3404.0 / +3247.1 | `(18→26,-0.831)`（富栄養での出芽抑制） |
| `long_unconnected` s4 `top_sensing` | `trained` / `harsh` | `neutral` / `deleterious` | 8640.3 / 5750.2（生存） | **9332.3 / 7209.2**（生存） | −692.0 / −1458.9 | **+7584.5 / +6982.8** | `(18→26,-0.905)`（富栄養での出芽抑制） |
| `long_unconnected` s4 `dominant` | `trained` / `harsh` | `no_active_sensing_edges` (×2) | 435.5 / 236.6（絶滅） | 435.5 / 236.6（絶滅） | 0.0 / 0.0 | −1312.3 / +10.3 | なし |
| `long_blind` s0 `dominant` | `trained` / `harsh` | `blind_control` (×2) | **9341.3 / 8197.8**（生存） | 同左 | 0.0 | **+7593.5 / +7971.5** | なし（`reproduce` 喪失・`max_gen=0` の 56 細胞・31 結合不稔出芽コロニー） |
| `long_blind` s1 `dominant` | `trained` / `harsh` | `blind_control` (×2) | 1356.7 / 547.7（生 / t=102 絶滅） | 同左 | 0.0 | −391.1 / +321.4 | なし |
| `long_blind` s3 `dominant` | `trained` / `harsh` | `blind_control` (×2) | 3105.6 / 346.5（生 / t=55 絶滅） | 同左 | 0.0 | +1357.8 / +120.2 | なし |
| `long_blind` s4 `dominant` | `trained` / `harsh` | `blind_control` (×2) | 8041.0 / 5725.6（生存） | 同左 | 0.0 | +6293.2 / +5499.3 | なし |

- **観察（事実）:**
  - **`long_zero_wired` s4 `dominant`（`agent-000731`）の遮断差と実ゲノム解剖:** 現行閾値・単一初期位相（`p0`・原点開始）の厳崖検定では、ON が 300 区間生存・摂取 `3100.2` だったのに対し OFF は区間 116 で絶滅・摂取 `1094.4`（差 `+2005.8`）となり、`adaptive_sensing` と分類された（`trained` 環境では `+2.0%` の `neutral_hitchhiking`）。ただし実ゲノム・軌道を確認すると、① `bud_gate`（node `26`）が `gaussian(bias=0.9091)` へ変異して全 300 区間 `bud=0` の完全単細胞株となっており、`(20→28,+0.209)`（`grad_y→bud_dy`）は一度も発動していない、② `(19→27,+0.190)` は `(27→29,+0.924)` 経由で単細胞の `contraction` 代謝コストを微小摂動するのみ、③ 隠れノード経路 `(20→33,+1.0)` の出力辺は `(33→32,+0.00798)`（実効重み `+0.008`）、`(19→31,-0.0228)` は `gaussian` 上の微小負重みであり、④ `t=0〜80` の軌道は ON/OFF でほぼ一致した上で `t=98〜102` の極小ボトルネック（ON 3 細胞 vs OFF 1 細胞）で生死が分岐したものであった。したがって本例は「再現可能な単一軌道上の入力遮断差」ではあるが、**方向性走化性の自律獲得とは明確に区別される**。
  - **9×9 盤面での盲目進化と不稔出芽コロニーの出現:** Stage 1 では `long_blind` が 4/5 生存・平均摂取 `11172.1` で 3 群中最高だった。特に `long_blind` s0 は `reproduce_gate`（node `26`）が `gaussian(bias=1.0)` へ変異して **子孫 Agent 生殖を完全喪失（Stage 2 で `agent_births=0`, `max_generation=0`, `buds=994`）** し、低コストの `bud` のみで 56 細胞・31 結合（少なくとも 25 個の非連結クラスターへ断片化した単一 Agent の不稔出芽コロニー）へ拡大することで `trained=9341.3`・`harsh=8197.8` の高摂取を得た（世代交代を伴う第 10 診断の手組走化性 `5085.6`・15 世代とは異なる生存様式）。また `long_blind` の Stage 2 厳崖生存は 2/4（s0, s4 が生存、s1, s3 は絶滅）であり、一方 `long_unconnected` でも s0・s4 `top_sensing` は遮断 OFF だけで `3473〜7209` の大きな盲目適応利得を示した反面、ランダム符号の `add_connection` で生じた `(18→26, w≈-0.83〜-0.91)`（富栄養タイルでの出芽抑制）が `deleterious_sensing`（`-1012〜-1459`）として働いていた。
- **解釈（観察との分離）と限界:**
  - 3 群比較＋自動遮断検定＋実ゲノム解剖により、ボトルネック 3 の正体が明瞭になった：(1) 9×9 の狭い盤面＋結合輸送（`k=0.2`）下では、方向性走化性よりも「盤面両側を覆う盲目拡散や不稔出芽コロニー」への進化がはるかに速く大きな摂取利得（`+3200〜+7971`）を生む、(2) 未接続からの `add_connection` は 232 候補辺×ランダム符号ゆえに有害なセンシング辺を生みやすく、`long_zero_wired` で構造探索障壁を除いても、600 区間・9×9 の範囲では頑健な方向性走化性の自律獲得には至らなかった（s4 の `adaptive_sensing` 判定も単一初期位相での小集団ボトルネック分岐によるもの）。
  - **代表抽出の主要制約:** 連続パラメータ変異下では `long_blind` s0（そもそも 1 Agent 生存）を除く **全 8/8 の多個体生存 run で全生存 Agent が互いに異なる `genome_hash` を持った（`survivor_count=1`, `frac=0.030〜0.063`）**。そのため `long_zero_wired` s4 を含むすべての `dominant` 代表は `-count` ではなく最大世代タイブレークによる単一個体抽出であり、集団全体の表現型代表性を測るには今後クレード単位集計や上位 $k$ 株サンプリング、および左右反転位相（`p0`/`p1`）両開始での頑健性検定が望ましい。
- **成果物と検証:**
  - `outputs\evolved_sensing_audit_v1\summary.json`、`arena_evolution_comparison.png`、および `stage1/`（15 run）・`stage2/`（34 run）ディレクトリ（ラベル重なり・カラーバー修正版プロットは `outputs\evolved_sensing_audit_v1_plots\ablation_causal_audit.png` / `evolved_spatial_snapshots.png`）。実験時の HEAD は `bb6bc08` で未コミットの実装を含む（対象ソース SHA-256 と実行時間は `summary.json` と各 `metadata.json` に記録）。
  - `tests\test_evolved_sensing_audit.py`（新規 3 件）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **787 passed**（回帰なし）。

## 長期ブランチ第15診断: 最小 2 物質クロスフィーディング（`A → Type 0 → 排泄 B → Type 1`）と複数系統共存

**状態:** 承認済み・実行済み（全 13 run＋13 独立再実行完走・完全一致）  
**問い:** opt-in の副産物資源プール B（`ByproductConfig`；外部再生 0・Type 0 の実支払代謝費の `excretion_fraction` 倍から排泄・保存的 2D 拡散＋減衰）と離散遺伝代謝型 `metabolism_type ∈ {0, 1}`（Type 0 は資源 A 摂取＋排泄 B、Type 1 は資源 B のみ摂取・B へ再排泄なし）を `SharedLifecycleWorld` に導入し、(Part A) 無変異共培養で **「Type 1 の資源 B 必須依存（Type 1 単独餓死）」「Type 0 + Type 1 の 300 区間持続共存と総生態系エネルギー摂取量の増加」** を因果実証し、(Part B) 単一の Type 0 始祖から `metabolism_mutation_prob=0.10`＋CPPN 変異で自律進化させた際に、排泄あり（`0.80`）と排泄なし対照（`0.0`）の間で **自律的な 2 栄養段階分化・自己繁殖する Type 1 系統の持続共存** が再現するかを検証する。  
**証拠レベル:** Part A は手組の 22 入力エネルギーゲート付き走化性始祖（`energy_gated_sensing_genome`）による機構・必須依存実証、Part B は単一 Type 0 始祖からの 5 seed 自律分化・共存比較（新規代謝経路の de-novo 合成や相互共生・OEE の証拠ではない）。

### 追加した契約（opt-in・既定 `byproduct=None` は既存と完全同一）

- **`ByproductConfig` と `ResourceGridConfig.byproduct: ByproductConfig | None = None`（`simulation\shared_lifecycle.py`）:**
  - パラメータ: `capacity >= 0`, `initial_fill ∈ [0, 1]`, `excretion_fraction ∈ [0, 1]`, `diffusion_rate ∈ [0, 0.25]`, `decay_rate ∈ [0, 1]`。`ResourceGrid` の共通内部ヘルパー（`_harvest_pool`, `_deposit_pool_batch`, `_diffuse_pool`）を資源 A・B で共有し、`byproduct=None` 時は従来の単一プール経路とビット完全一致。
  - `harvest()` は戻り値シグネチャ `(total_taken, per_cell)` を保ちつつ、`byproduct` 有効時は `metabolism_type==0` を資源 A、`metabolism_type==1` を資源 B へ完全分離（同一 Cell が両プールを採取しない；土壌疲弊と `scarce_recipients` は資源 A のみ）。`sense_local(position, *, metabolism_type=0)` は Type 1 に対して `byproduct_amounts / byproduct.capacity`（`capacity <= 0` は `(0,0,0)`）を返す。
- **代謝型 `metabolism_type ∈ {0, 1}` と独立 RNG ストリーム `'META'`（`0x4D455441`）:**
  - `LifecycleAgent` と `SharedLifecycleWorld` に `initial_metabolism_type=0`, `second_metabolism_type=None`, `metabolism_mutation_prob=0.0` を追加（Type 1 や `metabolism_mutation_prob > 0` は `resource_config.byproduct` を必須検証）。`metabolism_mutation_prob > 0.0` 時のみ独立タグ `'META'` の RNG で `0 ↔ 1` 反転し、既存の `'MUTA'` / `'BPRO'` / `'STRU'` ストリームを一切乱さない。
- **厳密な 3 プール＋全系熱力学保存則（永久機関禁止）:**
  - 排泄は `step()` 内の `_apply_metabolism()` 直後・`_apply_deaths()` 直前に専用 `_excrete_byproduct()` で実行し、Type 0 Cell が実際に支払った `maint_paid + action_paid`（`min(energy, due)` クランプ後）の `excretion_fraction` 倍を上限として `deposit_byproduct_batch()` で順序不変に堆積する。Type 1 は B へ再排泄しない。
  - **Pool A:** $\Delta A = \text{regen}_A - \text{intake}_A + \text{corpse\_return}_A$
  - **Pool B:** $\Delta B = \text{byproduct\_excreted} - \text{intake}_B - \text{byproduct\_decayed}$（かつ $0 \le \text{byproduct\_excreted} \le \text{excretion\_fraction} \cdot \text{type0\_metabolic\_paid}$）
  - **Pool C（Cell）:** $\Delta C = (\text{intake}_A + \text{intake}_B) - \text{maint\_paid} - \text{action\_paid} - \text{bud} - \text{reproduce} - \text{death\_lost}$
  - **全系恒等式:** $\Delta(A + B + C) = \text{regen}_A - \bigl[(\text{maint\_paid} + \text{action\_paid} - \text{byproduct\_excreted}) + \text{bud} + \text{reproduce} + (\text{death\_lost} - \text{corpse\_return}_A) + \text{byproduct\_decayed}\bigr]$（正味代謝散逸 $\ge 0$、$\text{regen}_A = 0$ で $A+B+C$ 単調非増加）。`_conservation_errors()`（`experiments\shared_lifecycle\ecology.py`）で全ステップ・累計を自動検証し、新 8 列（`total_byproduct`, `intake_a`, `intake_b`, `byproduct_excreted`, `type0_agents`, `type1_agents`, `type0_cells`, `type1_cells`）と共存・Type 1 自己繁殖集計・`lineage`×`agent_birth` の 2 重照合を追加。

### 実験条件と実行結果（`outputs\crossfeeding_v2`）

- **共通条件:** `7×7` グリッド（`cell_size=1.2`, `capacity=4.0`, `regen=0.40`, `diffusion_rate=0.05`）、`ByproductConfig(capacity=3.0, initial_fill=0.0, excretion_fraction=0.80 or 0.0, diffusion_rate=0.15, decay_rate=0.005)`、`max_cells=64`, `initial_energy=4.5`（初期エネルギーのみでの無摂取生殖を防止）, `energy_max=8.0`, `maintenance=0.4`, `max_age=40`, `corpse_return=0.0`、始祖 `energy_gated_sensing_genome()`（22 入力、`state[0..1]` 回転振動 `(0.7, -1.3; 1.3, 0.7)`、`bud_gate` node 26 と `reproduce_gate` node 30 を入力 21 `norm_energy` でゲート、`bud_dx/dy`・`reproduce_dx/dy` に回転 `0.8`＋勾配 `1.5` 操舵）、各 300 区間。
- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -u -m experiments.shared_lifecycle.crossfeeding --out outputs\crossfeeding_v2 --save-gif`（再実行時は別の空の出力先を指定）。
- **技術的検証:** 全 13 run（Part A: 3 条件＋Part B: 2 条件×5 seed）が `status=completed`、全 13 run で独立再実行が完全一致（`all_replays_matched=True`）、保存誤差は資源/全系 $\le 6.68\times 10^{-12}$・Cell エネルギー $\le 4.75\times 10^{-12}$（許容 `1e-8`）。

#### Part A: 無変異 3 条件の機構・必須依存実証（seed 0, 300 区間）

| 条件 | 最終生存（T0 / T1 Agent, Cell） | 共存区間 | 累計 `intake_a` | 累計 `intake_b` | 総摂取量 | 累計排泄 B / 最終 B | Type 1 自己繁殖数（最大世代） |
|---|---|---:|---:|---:|---:|---:|---:|
| `type1_alone` | 絶滅（区間 10） | 0 / 300 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 | 0（0） |
| `type0_alone` | 26 / 0（30 cells） | 0 / 300 | 5412.3 | 0.0 | 5412.3 | 346.2 / 145.0 | 0（全体 16） |
| `coculture_crossfeeding` | **26 / 8（44 cells）** | **300 / 300** | 5238.9 | **1566.7** | **6805.6（+1393.4）** | 1800.4 / 90.1 | **61**（Type 1 最大 8、全体最大 14） |

#### Part B: 単一 Type 0 始祖からの自律 2 栄養段階分化（5 seed `0..4`, 300 区間, `metabolism_mutation_prob=0.10`＋CPPN 変異）

| 条件 | 最終共存 seed 数 | 平均共存区間 | 平均最終 T0 / T1 Agent | 平均 `intake_a` | 平均 `intake_b` | 平均総摂取量 | 平均 Type 1 自己繁殖数（範囲） |
|---|---:|---:|---:|---:|---:|---:|---:|
| `radiation_with_excretion`（`0.80`） | **5 / 5** | **274.6 / 300**（265〜285） | 18.4 / **8.0**（4〜12） | 5091.2 | **1559.7**（1165.9〜1779.1） | **6650.9（+23.1%）** | **51.0**（46〜57） |
| `radiation_no_excretion`（`0.0` 対照） | 2 / 5※（一過的変異児 1 体ずつ） | 91.8 / 300（一過的変異児のみ） | 20.2 / **0.4**（0〜1） | 5402.0 | **0.0**（全 seed 0） | 5402.0 | **0.0**（全 seed 0） |

※ `radiation_no_excretion` の最終 Type 1 生存（seed 1, 2 で各 1 体）は `metabolism_mutation_prob=0.10` により Type 0 親から終盤に誕生した一過的 `0 → 1` 変異児であり、全 5 seed で `intake_b = 0.0`・Type 1 親からの自己繁殖は `0` 回だった。

- **観察（事実）:**
  - Part A では、`type1_alone` は豊かな資源 A 上でも `intake=0.0` のまま区間 10 で餓死し、`type0_alone` では未使用の資源 B がグリッド容量上限付近（`145.0 / 147.0`）まで堆積した。一方 `coculture_crossfeeding` では Type 0 と Type 1 が全 300 区間にわたり持続共存し、Type 1 が資源 B のみで 61 回自己繁殖（Type 1 最大世代 8、`intake_b=1566.7`）することで、最終細胞数（30 → 44, `+46.7%`）と総生態系エネルギー摂取量（`5412.3 → 6805.6`, `+1393.4` / `+25.7%`）がともに大幅増加した。
  - Part B では、単一の Type 0 始祖から出発しても、`excretion_fraction=0.80` 条件では 5/5 seed で `0 → 1` 変異由来の Type 1 系統が副産物 B ニッチへ定着し、Type 1 親からの自己繁殖（46〜57 回/seed、平均 51.0 回）・平均 274.6/300 区間の共存・最終 4〜12 体（平均 8.0 体）の Type 1 生存を達成した（総摂取量も `+1248.9` / `+23.1%` 増）。`excretion_fraction=0.0` 対照では `0 → 1` 変異児（17〜35 回/seed）が一過的に誕生しても全 seed で `intake_b=0.0`・Type 1 自己繁殖 0 回に留まり、自己維持系統は一度も成立しなかった。
- **解釈（観察との分離）と限界:**
  - 本診断は「片利共生型クロスフィーディング（`A → Type 0 → B → Type 1`）により、厳密な熱力学保存則（20% の散逸損失あり）の下で 2 栄養段階・複数系統の持続共存と自律的ニッチ分化が成立すること」を因果実証した（従来の単一資源系での単系統占有からの明確な質的転換）。
  - 限界：(1) 代謝型は離散 2 値（`0/1`）の直接遺伝であり、CPPN から新化学反応を de-novo 獲得したものではない、(2) Type 1 から Type 0 への逆方向利益（相利共生・B の毒性除去）や捕食・寄生、3 段階以上の食物網は今回の範囲外、(3) 始祖は手組のエネルギーゲート付き 22 入力ゲノムであり、ランダム初期ゲノムからの自然発生は実証していない、(4) Part B の `radiation_with_excretion` には `0 → 1` の新規変異流入（12〜25 回/seed）も共存維持に寄与するため、純粋な無変異維持の証拠は Part A の 300/300 共存（`type1_parent_births=61`, Type 1 最大世代 8）が担う。
- **成果物と検証:**
  - `outputs\crossfeeding_v2\summary.json`、`part_a_crossfeeding.png`、`part_b_radiation.png`、`crossfeeding_spatial_snapshot.png`、`crossfeeding_animation.gif`（Part A 3 パネルアニメーション）、および `part_a/`（3 run）・`part_b/`（10 run）。
  - `tests\test_shared_lifecycle.py`（新規 3 件・計 86 件）、`tests\test_crossfeeding.py`（新規 3 件）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **793 passed**（回帰なし）。

---

## 案 3 Step 3-A: 3 組織発生分化・粗視化関節曲げ（`AngularHinge`）・純線形 RFT の共有生態系接続

**状態:** 承認済み・実行済み（Step 3-A 完了；Step 3 全体は継続中。全 21 run + 21 独立再実行完走・完全一致、総実行時間 `71.9s`）  
**問い:** Step 1〜2（`MinimalOrganismContract_ja.md` の Step 2-A''）で 1 個体アリーナ実証済みの 3 組織発生分化（`0:幹 / 1:筋肉 / 2:骨格`）・粗視化関節曲げ（`AngularHinge`）・純線形 RFT（`quadratic_drag=0.0`）を `SharedLifecycleWorld` へ opt-in 接続したとき、(Part A・手組機構実証) 単一種細胞から 4 細胞・2 ヒンジ・3 組織鎖へ発生し軸収縮ゼロ（`contraction=0`）の純屈曲進行波だけで駆動する個体は、軸ばね限定・等方粘性・駆動オフ対照では到達不能な富栄養パッチへ自力遊泳で到達・採餌・生存できるか、(Part B・記述的進化比較) 左右反転マクロ勾配＋22 入力センシング生態系（均一維持費 `0.40`）において `tissue_bending` / `axial_only` / `homogeneous_tissue` の 3 条件間にどのような差が生じるか。  
**証拠レベル:** Part A は手組 22→15 純 CPPN＋対照介入・半刻み収束・等方解析解照合による「3 組織発生 → 純屈曲 RFT 遊泳 → 採餌・生存」の因果的機構実証（進化獲得ではない）。Part B は 5 seed の記述的比較であり、全 seed で 3 細胞以上の体とヒンジが発生しなかった（`hinge_intervals == 0`）ため、自律進化下での屈曲推進比較自体は未検証（比較不成立）である。

### 追加した世界法則・解釈器・ハーネス契約（opt-in・既存完全互換）

- **解釈器の拡張（`simulation\bending_organism.py`）:** `BendingOrganismInterpreter` を `slot_defs` と `raw_size`（既定 `12`）で一般化し、Step 2-A''（`18 -> 12`）と完全互換のまま `SharedLifecycleWorld` 向け `15` 出力（`state[0..3]=0..3, bud=4..6, contraction=7, reproduce=8..10, child_profile_logits=11..13, bend=14`）を共有可能とした。
- **`SharedLifecycleWorld` の 3 組織・関節曲げ接続（`simulation\shared_lifecycle.py`）:**
  - `EnergyCostConfig.bend_cost_rate: float = 0.0`（既定 `0.0` で既存完全互換）。
  - `SharedLifecycleWorld(..., tissue_bending: bool = False, homogeneous_tissue: bool = False, axial_only: bool = False)` を追加。`tissue_bending=False` 時は既存 P5-01〜P5-05・第 1〜15 診断とビット単位で同一（`18_basic_birth_profile1`・`22_sensing`・`26_signaling` の変更前スナップショット・イベント・収支と完全一致）。
  - `tissue_bending=True` 時は `output_size == 15`・`birth_profile == 0`・`profile_one_reproduce_enabled == False` を強制（幹細胞 `profile=0` のみ生殖可能、筋肉 `profile=1` は出芽不可、骨格 `profile=2` は収縮・曲げ不可）。`homogeneous_tissue=True` 時は全細胞へ `HOMOGENEOUS_BENDING_PRESET` を適用し出芽の `child_profile` を `0` 固定。`axial_only=True` 時は `AngularHinge` を生成せず曲げコマンド・曲げコストもゼロ固定。
  - **ヒンジ生成・更新・コスト:** 同 Agent 内の `PhysicalBond` グラフから次数 $\ge 2$ の細胞をピボットとする全ソート済み隣接ペア `(u, pivot, v)` に `AngularHinge(u, pivot, v, rest_angle=0.0)` を動的生成・死亡プルーニングし、物理ステップ時に細胞別 `stiffness` / `max_strain` / `bend_stiffness` / `max_bend_angle` を渡す。曲げエネルギー費は `bend_cost_rate * abs(applied_bend)` を `action_due` へ合算し、`maint_paid` / `contraction_cost_paid` / `bend_cost_paid` を比例配分して厳密保存則を維持する（ピボットがヒンジを持たない場合は適用曲げ `0.0`・曲げ費 `0.0`）。
- **生態系ランナーの互換拡張（`experiments\shared_lifecycle\ecology.py`）:** `profile_one_reproduce_enabled: bool | None = None`（`None` 時は `not tissue_bending` に解決、`tissue_bending=True` で `True` を渡すと `ValueError`）および `tissue_bending` / `homogeneous_tissue` / `axial_only` を追加。`tissue_bending=False` 時は既存の CSV 列・summary キーを不変に保ち、`tissue_bending=True` 時のみ 5 列（`profile2_cells`, `hinge_count`, `hinge_agents`, `mean_abs_applied_bend`, `bend_cost_paid`）と 13 summary キー（`non_stem_agent_births`, `hinge_intervals`, `multicellular3_intervals`, `non_stem_cell_intervals` 等）を追記する。

### Consequential Decision（Part A 較正調整・承認済み）

- **決定:** Part A 手組スイマー実験の変位検証点を `check_interval=200`（`mechanism_steps=300`）、初期・最大エネルギーを `initial_energy=energy_max=28.0`、発生後 4 細胞鎖の配置を `muscle(-2,0)-stem(-1,0)-stem(0,0)-skeleton(+1,0)`（富栄養パッチ境界 `x=+2.25` までの初期距離 `1.25`）とした。
- **理由:** `BENDING_TISSUE_PRESETS[0]`（幹細胞: `bend_stiffness=5.0, max_bend_angle=0.50`）と純線形 RFT（`drag=0.20, bond_normal_drag=6.0, quadratic_drag=0.0`）・`contraction=0` の下では、理想矩形波駆動でも `T=100` での COM x 変位物理上限が `~0.53`（純 CPPN 実測 `+0.483`）であり `delta_com_x(100) >= 1.0` が物理的に到達不能だったため。また初期先端を `x=+2.0` とすると `isotropic` 対照のその場振動が境界 `x=+2.25` に一瞬触れて摂取が非ゼロ化する問題があり、開始位置を左へ 1 細胞ずらすことで対照群の摂取を厳密に `0.0` へ分離した。
- **退けた代替案:** `BENDING_TISSUE_PRESETS` の物理定数（`bend_stiffness` 等）を Part A 専用に引き上げる案は Step 2-A'' との定数一貫性を崩すため不採用。`T=100` のまま変位ゲートを `>= 0.4` に引き下げる案よりも、物理定数を一切変えず 1 細胞直径超（`>= 1.0`）の明確な移動量と全対照餓死・採餌生存分離を同時に満たす `check_interval=200, E=28.0` を選択した。

### 実験条件と実行結果（`outputs\bending_ecology_step3a_v1`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -u -m experiments.shared_lifecycle.bending_ecology --out-dir outputs\bending_ecology_step3a_v1 --timeout-seconds 180.0`（再実行時は別の空の出力先を指定）。
- **共通純線形 RFT 物理:** `dt=0.01`（半刻みのみ `0.005`）, `drag=0.20`, `bond_normal_drag=6.0`（等方のみ `0.0`）, `quadratic_drag=0.0`, `spring_stiffness=10.0`, `repulsion_stiffness=100.0`, `max_strain=0.20`, `max_overlap=0.35`, `max_bond_ratio=2.2`, `max_speed=15.0`, `max_cells=64`。
- **技術的検証:** 全 21 run（Part A 6 + Part B 15）が `status=completed`（物理発散・タイムアウト 0 件、最大単一ラン時間 `0.57s << 180.0s`）、全 21 run で独立再実行が完全一致（`replay_exact_match=True`）、保存誤差は全 run で資源 $\le 6.8\times 10^{-13}$・Cell エネルギー $\le 6.3\times 10^{-13}$（許容 `1e-11`）、全 run で `non_stem_agent_births == 0`。

#### Part A: 手組 22→15 純 CPPN 3 組織屈曲スイマー機構検証（`9×9`, `cell_size=0.9`, 富栄養 `ix>=7 [x>=2.25]`, `E0=Emax=28.0`, `m=0.025`, `c_cost=b_cost=0.01`, `contraction=0`, `reproduce=0`, 300 区間, 手組機構実証・非進化）

| 条件 | 設定 | `T=200` 細胞（組織内訳） | `T=200` ヒンジ | `ΔCOM_x(200)` | 結果（絶滅区間） | 最終 Cell | 累計摂取 | 累計曲げ費 |
|---|---|---|---:|---:|---|---:|---:|---:|
| `bending_rft` | 3 組織・純線形 RFT・`dt=0.01` | 4（`0:2, 1:1, 2:1`） | 2 | **+1.2515** | **生存**（—） | **4** | **66.40** | 6.794 |
| `bending_rft_half_dt` | 3 組織・純線形 RFT・`dt=0.005` | 4（`0:2, 1:1, 2:1`） | 2 | **+1.2520** | **生存**（—） | **4** | **66.40** | 6.794 |
| `homogeneous_tissue` | 均質プリセット・純線形 RFT | 4（`0:4`） | 2 | **+1.3368** | **生存**（—） | **4** | **77.60** | 7.826 |
| `axial_only` | 3 組織・ヒンジ無効（`0` 本） | 4（`0:2, 1:1, 2:1`） | 0 | **+0.0000** | **餓死**（t=252） | 0 | **0.00** | 0.000 |
| `isotropic` | 3 組織・等方抗力（`RFT=0`） | 4（`0:2, 1:1, 2:1`） | 2 | **+0.0000** | **餓死**（t=206） | 0 | **0.00** | 4.616 |
| `drive_off` | 3 組織・純線形 RFT・駆動オフ | 4（`0:2, 1:1, 2:1`） | 2 | **+0.0000** | **餓死**（t=252） | 0 | **0.00** | 0.000 |

- **Part A ゲート判定（全通過）:** `dt=0.01` vs `dt=0.005` の相対差 `0.042%`（$\le 5\%$）、`isotropic` の `T=2..200` 変位と等方慣性ドリフト解析解（`0.0`）の誤差 `1.61e-15`（$\le 10^{-9}$）、全 3 対照に対する変位差 `+1.2515 >= 0.8`、および 300 区間での採餌生存 vs 3 対照餓死（`intake=0.0`）を確認した。

#### Part B: 記述的自律進化比較（左右反転マクロ勾配 `9×9`, `T_switch=40`, `cell_size=1.0`, `d=0.10`, `f=0.8`, `max_age=40`, 均一維持費 `0.40`, `c_cost=b_cost=0.10`, `SeparationConfig(1.5, 0.2)`, 22→15 最小始祖, 5 seed `0..4` × 300 区間）

| 条件 | 完走 / 比較有効性 | 生存（絶滅区間） | 平均最大 Cell | 平均累計摂取 | 平均 `birth` / `bud` | 最大世代 | 累計ヒンジ区間（最大ヒンジ） | 平均 3 細胞以上区間 | 平均非幹細胞区間 |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| `tissue_bending` | 5/5 完走・**比較不成立**（`hinge_intervals=0`） | 0/5（86–211） | 10.2 | 390.2 | 22.6 / 15.2 | 4 | **0**（0） | **0.0** | 51.0 |
| `axial_only` | 5/5 完走（基準対照） | 0/5（86–211） | 10.2 | 390.2 | 22.6 / 15.2 | 4 | 0（0） | 0.0 | 51.0 |
| `homogeneous_tissue` | 5/5 完走・**比較不成立**（`hinge_intervals=0`） | 0/5（97–175） | 11.4 | 429.0 | 30.4 / 16.2 | 4 | **0**（0） | **0.0** | 0.0 |

- **観察（事実）と解釈の分離:**
  - **Part A:** 単一種細胞から 2 区間で 4 細胞・2 ヒンジ・3 組織鎖が発生し、`quadratic_drag=0` の純線形 RFT＋純屈曲進行波（`contraction=0`）だけで富栄養パッチへ到達・採餌・300 区間生存した一方、ヒンジ無効・等方粘性・駆動オフの全 3 対照は移動量 `0.0000`・摂取 `0.00` で餓死した。なお `homogeneous_tissue` は均質プリセットの `max_bend_angle=0.65`（幹細胞 `0.50` より大）により 3 組織版より速く到達（`+1.3368`, `intake=77.60`）しており、本 Part A は 3 組織が均質体を上回る優位性ではなく「3 組織＋ヒンジ＋純線形 RFT の生態系採餌ループ成立」を示す。
  - **Part B:** 全 15 run で 3 細胞以上の多細胞体（`multicellular3_intervals=0`）およびヒンジ（`hinge_intervals=0`）が一度も発生せず、全 seed が区間 86–211 で絶滅したため、`tissue_bending` と `axial_only` は物理が完全に同一となり全 5 seed で一致した（屈曲推進の進化的評価としては**未検証／比較不成立**）。一方、`tissue_bending` / `axial_only` では非幹細胞（筋肉・骨格）への分化自体は平均 51.0 区間（4/5 seed）発生しており、`homogeneous_tissue` の方が出生数・累計摂取が多かった（`30.4 vs 22.6`, `429.0 vs 390.2`）差は、ヒンジ推進ではなく「非幹細胞分化によって生殖・出芽可能な幹細胞比率が下がるコスト」に起因する。
- **成果物と検証:**
  - `outputs\bending_ecology_step3a_v1\suite_summary.json`、`part_a\part_a_summary.json`、`part_a\part_a_mechanism.png`、`part_a\part_a_foraging_swim.gif`、`part_b\part_b_summary.json`、`part_b\part_b_evolution.png`、`part_b\part_b_final_snapshots.png`、および全 21 run ディレクトリ。
  - `tests\test_bending_ecology.py`（新規 10 件：15 出力スロット/クリップ、互換/バリデーションガード、3 組織分化・幹細胞限定生殖、ヒンジ生成/プルーニング/再出芽、正曲げ方向検証、コマンド/コストゲートと複数 Agent 非干渉、90°/180° 回転体への安定出芽、`run_single_ecology` 厳密保存スモーク、Part A 4 細胞鎖発生＋等方解析解一致検証）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **861 passed**（回帰なし）。

---

## 案 3 Step 3-B（案 A）: 3 細胞ヒンジ付き始祖での共有生態系 3 条件自律進化ベースラインと事後 RFT 遊泳検定

**状態:** 承認済み・実行済み（Step 3-B 完了；Step 3 全体は継続中。全 30 run + 30 独立再実行 + 1,195 ゲノム事後単離検定完走・完全一致、総実行時間 `597.03s`）  
**問い:** コア `simulation\` を無変更のまま、Step 3-A Part B の 2 つの技術的ボトルネック（2 細胞始祖によるヒンジ不在と、`SeparationConfig(1.5, 0.2)`＋厳崖反転による早期絶滅）のみを解消した「3 細胞・1 ヒンジ・初期未配線（`bend` / `profile_logits` への入力辺ゼロ）始祖＋標準分離キック `SeparationConfig(1.5, 0.8)`＋生存可能半平面反転レジーム」において、`tissue_bending` / `axial_only` / `homogeneous_tissue` の 3 条件（`10 seed × 600 区間`）は有効な比較条件（多 seed 生存・ヒンジ常時稼働・非幹細胞分化稼働）を満たすか。また、その 600 区間自律進化下で `bend` 配線・非幹細胞分化・事後単離純線形 RFT 遊泳能力（等方解析解対照比）にどのような差が生じるか。  
**証拠レベル:** 10 seed の自律生態系比較（生存・採餌・世代・配線出現・事後単離遊泳能力の記述的・因果対照付き観測）。初期 3 細胞鎖トポロジは人間が与えたベースライン始祖であり、多細胞体そのものの自然発生や OEE の証拠ではない。また、自発的連続 RFT 遊泳の創発はこの条件・予算では**未達（否定結果）**である。

### 実験契約と設計判断（コア `simulation\`・`ecology.py` 無変更）

- **ハーネスとテスト:** `experiments\shared_lifecycle\bending_ecology_evolution.py`（新規）および `tests\test_bending_ecology_evolution.py`（新規 5 件）。`simulation\` と `experiments\shared_lifecycle\ecology.py` は一切変更せず、既存の `run_single_ecology(..., save_final_genomes=True)` を再利用した。
- **3 細胞・1 ヒンジ直鎖始祖（`minimal_hinged_bending_founder_genome`）:** 22 入力・15 出力・隠れ 0・接続 11 本。`bud_dx = 1 - 2 * mask[0]`, `bud_dy = 0` により単一種細胞から正確に 2 区間で一直線 3 細胞鎖 `(-1,0)-(0,0)-(+1,0)`（1 ヒンジ、中央幹細胞の次数 2）へ発生して出芽を停止し、出力 `bend`（node 36）および `profile_logits`（nodes 33..35）への初期入力辺とバイアスは厳密に `0.0`（初期 `bend=0`、全細胞 `profile=0` 幹細胞）。
- **生態系・物理・変異設定:** Step 3-A と同じ純線形 RFT 物理（`dt=0.01, drag=0.20, bond_normal_drag=6.0, quadratic_drag=0.0`）・均一維持費 `0.40`・`c_cost=b_cost=0.10`・`max_cells=64`・`MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)`・`StructuralMutationConfig(0.10, 0.10, 6, 20, 1.0)` を維持し、分離キックを標準の `SeparationConfig(1.5, 0.8)` に戻した上で半平面反転資源環境を `9×9, cell_size=1.0, rich=0.9, poor=0.20, T_switch=80, max_age=80, capacity=2.5, diffusion_rate=0.10, initial_fill=0.8` とした。
- **事後配線監査と事後単離 RFT vs 等方遊泳検定:** 各 run の `final_genomes.json` 全生存個体（計 1,196 個体、ユニーク 1,195 ゲノム）に対し、(1) `bend` バイアス非ゼロ率・動的入力→`bend` 接続率・`profile_logits` への入力辺率を自動集計し、(2) 無資源・生殖なし・分離キックなし（`SeparationConfig(1.5, 0.0)`）・`E0=Emax=28.0, m=0.025, c_cost=b_cost=0.01`・120 区間の単離水槽で各ゲノムを再発生させ、発生完了時刻 `t_settle`（連続 5 区間細胞数不変）以降の正味変位を「純線形 RFT」と「等方抗力対照（`bond_normal_drag=0.0`）」で比較した（発生が収束しない個体は `unsettled_development` として明示分離し、等方対照は `t_settle` 時点の初速からの 2D 等方慣性ドリフト解析解と照合）。

### 実行結果（`outputs\bending_ecology_step3b_v1`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -u -m experiments.shared_lifecycle.bending_ecology_evolution --out-dir outputs\bending_ecology_step3b_v1 --timeout-seconds 180.0`（再実行時は別の空の出力先を指定）。
- **技術的検証と保存則閾値の注記:**
  - 全 30 run が `status=completed`（失敗 0・タイムアウト 0）、全 30 run で独立再実行が完全一致（`replay_exact_match=True`）、全 30 run で `non_stem_agent_births == 0`、**全 3 条件 10/10（計 30/30）生存**を達成した。
  - **保存則の正直な記録:** 生成済み `outputs\bending_ecology_step3b_v1\suite_summary.json` 上は、当初ハードコードしていた絶対閾値 `_CONSERVATION_TOL = 1e-11` を 600 区間・累計摂取 `10,000〜12,000` 規模の 18/30 run がごく僅かに超えたため `strict_conservation_ok=False` / `run_integrity_ok=False` / `comparison_valid=False` と記録されている。しかし全 30 run の実測最大誤差は資源 `2.52e-11`（`axial_only` seed 6）・Cell エネルギー `2.43e-11`（`homogeneous_tissue` seed 9）であり、相対誤差は `~2e-15`（IEEE-754 float64 累積丸め水準、`ecology.py` の保存不変条件 `1e-8` より約 400 倍厳密）に収まっている。元成果物 `suite_summary.json` は無改変で保全し、コード側の `_CONSERVATION_TOL` のみ将来の 600 区間ラン向けに `1e-9` へ調整した。

#### 3 条件生態系比較（10 seed `0..9` × 600 区間, 純線形 RFT）

| 条件 | 生存 | 平均累計摂取（中央値） | 平均最大世代（最大） | 平均ヒンジ区間（稼働 seed） | 平均非幹細胞区間（稼働 seed） | 平均 `|bend|` [rad] | 平均累計曲げ費 |
|---|---|---:|---:|---:|---:|---:|---:|
| `tissue_bending`（3 組織＋ヒンジ） | **10/10** | 10,095.9（9,945.4） | 15.3（19） | **538.0 / 600**（10/10） | **478.6 / 600**（10/10） | 0.0637 | 30.59 |
| `axial_only`（3 組織・ヒンジ 0） | **10/10** | 10,797.4（11,034.0） | 16.3（21） | 0.0 / 600（0/10） | **474.7 / 600**（10/10） | 0.0000 | 0.00 |
| `homogeneous_tissue`（均質＋ヒンジ） | **10/10** | **12,155.5**（12,617.6） | 16.2（22） | **579.2 / 600**（10/10） | 0.0 / 600（0/10） | 0.1165 | 64.41 |

#### 事後配線監査および事後単離 RFT vs 等方遊泳検定（最終生存 1,196 個体 / ユニーク 1,195 ゲノム）

| 条件 | 生存個体数 | `bend` bias ≠ 0 | 動的入力 → `bend` | 入力辺 → `profile_logits` | 単離検定 `ok`（未収束/絶滅/失敗） | `net_rft_disp` 平均 / 最大 | 生 `rft_disp` 最大 |
|---|---:|---:|---:|---:|---|---:|---:|
| `tissue_bending` | 399 | 96.5% | 1.0%（4/399） | **26.6%** | 394（3 / 2 / 0） | `-0.0004` / **`+0.0303`** | 0.1191 |
| `axial_only` | 382 | 96.3% | 4.7%（18/382） | 18.3% | 370（4 / 7 / 1） | `-0.0028` / `+0.0094` | 0.2215 |
| `homogeneous_tissue` | 415 | 98.3% | **18.1%**（75/415） | 12.8% | 404（6 / 4 / 0） | `-0.0005` / **`+0.0351`** | 0.3400 |

- **始祖単離ベースラインと解析解精度:** 始祖の単離検定は `net_rft_disp = 0.0`（3 組織/軸ばね `rft=iso=0.00998`, 均質 `0.01331`, 等方解析解誤差 $\le 9.06\times 10^{-16}$）。進化後全 1,168 件の `ok` 検定でも等方対照の 2D 慣性ドリフト解析解誤差はすべて $\le 3.87\times 10^{-15}$ だった。
- **観察（事実）:**
  - Step 3-A Part B のボトルネック（0/5 絶滅・0 ヒンジ）は完全に解消され、全 3 条件で 10/10 生存、`tissue_bending` で平均 `538.0/600` 区間のヒンジ稼働と `478.6/600` 区間の非幹細胞分化が同時成立した。
  - しかし 600 区間（15〜22 世代）の自律進化では、`tissue_bending` が `axial_only` や `homogeneous_tissue` を累計摂取・世代数で上回る現象は生じず、平均累計摂取は `homogeneous_tissue (12,155.5) > axial_only (10,797.4) > tissue_bending (10,095.9)` だった。
  - 事後配線監査では `bend` バイアス変異は 3 条件とも 96〜98% に広がった（中立ドリフト）一方、動的入力から `bend` への接続は `tissue_bending` で `1.0%`（4/399）に留まり、`homogeneous_tissue`（`18.1%`）や `axial_only`（`4.7%`）より低かった。
  - 事後単離検定では生 `rft_disp` が最大 `0.3400`（`homogeneous`）・`0.2215`（`axial_only`）・`0.1191`（`tissue_bending`）に達した個体が見られたものの、等方抗力対照がほぼ同一の変位（解析解誤差 $\le 3.87\times 10^{-15}$）を再現し、RFT 正味推進 `net_rft_disp` は最大でも `+0.0303〜+0.0351`（Step 3-A Part A の 4 細胞 2 ヒンジ進行波スイマー `+1.2515` の約 1/35）に留まった。上位個体の体サイズも 3 細胞（1 ヒンジ）のままだった。
- **解釈（観察との分離）と限界:**
  - **ホタテガイ定理（Scallop Theorem）の壁（仮説・構造的説明）:** 純線形 RFT 下で 3 細胞・1 ヒンジ（自由度 1）の体が往復屈曲しても対称性が破れず連続推進できない（初期片側折れ曲がりの反動 `~0.03` が上限）。連続 RFT 遊泳を自律進化させるには、4 細胞・2 ヒンジ以上への体節伸長と位相差進行波（または非可逆 2 自由度結合）の獲得が必要であり、600 区間（15〜22 世代）の無性点変異＋構造変異ではそこに到達していない。
  - **3 組織＋曲げコストの非対称（仮説）:** `tissue_bending` では非幹細胞への分化（`profile_logits` 接続 `26.6%`）が幹細胞比率を下げて生殖能力を減らす（`non_stem_agent_births == 0`）一方、`homogeneous_tissue` は全細胞が `profile=0` のまま生殖可能であり、さらに `tissue_bending` は遊泳リターンがないまま `bend_cost_paid = 30.59` を支払っていることが平均摂取差（`10,095.9 < 10,797.4 < 12,155.5`）と整合する。
  - **等方対照の重要性:** 事後単離検定に `t_settle` 以降の等方対照＋解析解照合を入れたことで、生変位 `0.12〜0.34` を「遊泳創発」と誤認するリスク（実体は出芽反動の慣性ドリフト）を明確に排除できた。
  - **限界:** (1) 固定 `Interpreter`・無性生殖（NEAT 交配・種分化なし）での 600 区間比較であり、`InterpreterGenome` や交配の生態系還流・4 細胞 2 ヒンジ始祖・より強い空間移動圧（急峻な貧栄養崖＋長距離パッチ）での進化可否は未検証、(2) 3 細胞直鎖始祖は設計済みベースラインであり、単細胞からの多細胞化進化そのものは別途課題として残る。
- **成果物と検証:**
  - `outputs\bending_ecology_step3b_v1\suite_summary.json`、`step3b_evolution_comparison.png`（4 パネル比較図・視覚確認済み）、および全 30 run ディレクトリ（各 `final_genomes.json` 含む）。
  - `tests\test_bending_ecology_evolution.py`（新規 5 件：3 細胞直鎖始祖トポロジ・初期未配線、設定検証、配線監査、単離 RFT/等方解析解検定と `unsettled_development` 検出、2 seed スモーク＋保存則/独立再実行/成果物/`FileExistsError`）。関連テスト `tests\test_bending_ecology_evolution.py tests\test_bending_ecology.py` → 15 passed、全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **866 passed**（回帰なし）。

---

## 案 3 Step 3-C（案 1）: `SharedLifecycleWorld` への `InterpreterGenome` 統合と 3 条件共進化・因果配線リセット検定

**状態:** 承認済み・実行済み（Step 3-C 完了；Step 3 全体は継続中。全 30 run + 30 独立再実行 + 745 ユニーク `(genome, interpreter)` ペアの対照配線リセット単離検定完走・完全一致、総実行時間 `612.20s`）  
**問い:** Step 3-B で確立した 3 細胞・1 ヒンジ直鎖始祖＋半平面反転レジームの上で、直接表現の `InterpreterGenome`（15 出力・幹細胞限定 `reproduce`・27 変異座位）を `SharedLifecycleWorld(tissue_bending=True)` へ opt-in 統合して `Genome × Profile × Interpreter` 三位一体を自律生態系へ接続したとき、(1) 既存非指定・既定経路とビット単位互換かつ幹細胞限定生殖不変条件（`non_stem_agent_births == 0`）を保てるか、(2) `interp_coevolution`（CPPN＋Interpreter 共進化）・`fixed_interpreter`（CPPN のみ・Step 3-B 相当）・`interp_only`（CPPN 固定＋Interpreter のみ）の 3 条件（`10 seed × 600 区間`, `interpreter_slot_mutation_prob=0.02`）で生存・繁殖回転・スロット配線多様性・動的 `bend` 配線率にどのような差が生じるか、(3) 同一 CPPN に対して進化後 `InterpreterGenome` と既定 `InterpreterGenome` を共通整定窓 `t_settle_common` で比較する対照配線リセット単離検定において、スロット再配線が純線形 RFT 推進へ因果効果を持つか。  
**証拠レベル:** 10 seed の自律生態系 3 条件比較および同一 CPPN に対する対照配線リセット因果検定（機構・スロット転用・変異負荷・個体別因果効果の観測。持続的な強 RFT 遊泳の集団的創発や OEE の証拠ではなく、600 区間・3 細胞 1 ヒンジ始祖の条件では集団中央値での遊泳優位は**未達（否定結果）**である）。

### 追加した `InterpreterGenome` 15 出力・生態系統合契約（opt-in・既存完全互換）

- **15 出力 `InterpreterGenome` の一般化（`simulation\interpreter_genome.py`）:**
  - `_layout(include_reproduce: bool)` で 12 出力（Step 2-B, `include_reproduce=False`, 24 座位, `schema_version=1`）と 15 出力（Step 3-C, `include_reproduce=True`, 27 座位, `schema_version=2`）を一元管理。
  - `include_reproduce=True` では `raw_size >= 15` を強制し、`P0`（幹細胞）のみ `reproduce` スロット（既定 `(8,9,10)`、計 11 座位）を持ち、`P1`/`P2`（筋肉・骨格）は `reproduce` スロットを持たない（各 8 座位、計 27 変異座位）ことで **構造的に `non_stem_agent_births == 0` を維持**。`canonical_hash()`（正規化 JSON の SHA-256）を追加し、`_key`・`mutate()`・`crossover_interpreter()`・`to_dict()`/`from_dict()` のすべてで `include_reproduce` と `P0.reproduce` を厳密に検証・保持する。
- **`SharedLifecycleWorld` / `LifecycleAgent` 統合（`simulation\shared_lifecycle.py`）:**
  - `SharedLifecycleWorld(..., interpreter_genome: InterpreterGenome | None = None, interpreter_slot_mutation_prob: float = 0.0)` を opt-in 追加。有効条件 `interp_active = (interpreter_genome is not None or interpreter_slot_mutation_prob > 0.0)` は `tissue_bending=True`・`include_reproduce=True`・`raw_size == 15`・`0.0 <= prob <= 1.0` を厳密検証する。
  - 非有効時（既定）は全 Agent の `interpreter_genome` を `None` とし、snapshot・events・lineage・metadata・`final_genomes.json` に `interpreter_*` キーを一切出力せず、Step 3-B 以前とビット単位完全一致する（変更前ゴールデンダイジェスト 3 種と照合済み）。
  - 有効時は全始祖（`second_genome` を含む）へ不変な `InterpreterGenome` を付与し、`reproduce` 時は CPPN 変異から独立した RNG ストリーム `SeedSequence([self.seed, 0x494E5452, child_agent_order])`（タグ `'INTR'`）で `parent_agent.interpreter_genome.mutate(rng, slot_mutation_prob=...)` を実行して子孫専用インスタンスを継承する。`bud` や親 Agent へは一切漏れない。
  - `_build_tissue_bending_interpreter(interpreter_genome=None)` を単一経路化し、`None` 時と `InterpreterGenome.default(raw_size=15, include_reproduce=True)` 時の `SlotDef` と全軌道・イベント・系統が完全一致することを保証した。
- **実験ランナーとハーネス（`experiments\shared_lifecycle\ecology.py`, `experiments\shared_lifecycle\interpreter_ecology_evolution.py`）:**
  - `ecology.py` へ opt-in 引数を透過させ、`interpreter_genome is not None` 時のみ `final_genomes.json` へ `interpreter_genome`（`from_dict()` 復元可能）・`interpreter_differing_loci` を保存し、イベントと系統の `interpreter_mutation_count` を照合する。
  - `interpreter_ecology_evolution.py` で 3 条件比較、スロット対応配線監査（`audit_interpreted_wiring`：全 3 Profile の `bend`・`profile_logits` について実際の割当添字から CPPN 出力ノードへ遡って動的入力到達性を判定）、および同一 CPPN に対する対照配線リセット単離検定（`run_paired_interpreter_ablation`：進化後 vs 既定の 4 水槽で共通整定窓 `t_settle_common = max(t_settle_evolved, t_settle_default)` を揃え、単離水槽で実際に発現し得るスロット変更 `tank_expressed` と、生殖専用・未発生組織のみの変更 `tank_unexpressed_only` を厳密分離）を実装した。

### 実行結果（`outputs\interpreter_ecology_step3c_v1`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.interpreter_ecology_evolution --out-dir outputs\interpreter_ecology_step3c_v1 --timeout-seconds 300`（再実行時は別の空の出力先を指定）。
- **技術的検証:** 全 30 run（3 条件 × 10 seed）が `status=completed`（失敗 0・タイムアウト 0）、全 30 run で独立再実行が完全一致（`replay_exact_matches=10/10 × 3`）、全 30 run で `non_stem_agent_births_total == 0`、保存誤差は全 run で資源 $\le 1.87\times 10^{-11}$・Cell エネルギー $\le 1.49\times 10^{-11}$（許容 `1e-9`）、単離等方対照の 2D 解析解残差は全ペアで $\le 3.45\times 10^{-15}$。

#### 3 条件生態系比較（10 seed `0..9` × 600 区間, `slot_mutation_prob=0.02`, 純線形 RFT）

| 条件 | CPPN / Interp 変異 | 生存 | `agent_birth` 中央値 | 最大世代中央値 | 最終生存 Agent / Cell 中央値 | Interp 累計変異数 | 最終平均乖離座位中央値（最大/27） | 生態内 `|bend|` 中央値 |
|---|---|---|---:|---:|---|---:|---:|---:|
| `interp_coevolution` | ON / ON | **10/10** | 491.0 | 15.5 | 28.5 / 48.5 | 2,768 | **6.64**（13） | **0.1386** |
| `fixed_interpreter` | ON / OFF | **10/10** | **601.0** | **16.0** | **42.0** / **50.0** | 0 | 0.00（0） | 0.0513 |
| `interp_only` | OFF / ON | 8/10 | 471.0 | 10.5 | 12.5 / 20.0 | 2,397 | **4.22**（10） | 0.0013 |

#### スロット対応配線監査および対照配線リセット単離検定（最終ユニーク `(genome, interpreter)` ペア）

| 条件 | ユニークペア数 | 動的 `bend` 配線（`P0` / `P1`） | 単離 `ok`（`tank_expressed` / `unexpressed_only`） | 生 `rft_disp` 最大（`>0.3` 件数） | 異方比 `>1.5` 件数 | 発現ペア `Δrft_disp`（改善 / 中立 / 悪化） | `Δrft_disp` 中央値 / 平均 / 範囲 |
|---|---:|---|---:|---|---:|---|---|
| `interp_coevolution` | 272 | **146 (53.7%)**（73 / 59） | 245（220 / 25） | 0.2118（0） | 11 | 17 / 156 / 47 | `0.0000` / `-0.0032` / `[-0.0749, +0.0317]` |
| `fixed_interpreter` | 399 | 4 (1.0%)（4 / 4） | 394（0 / 0） | 0.1191（0） | 15 | — | — |
| `interp_only` | 74 | **25 (33.8%)**（10 / 15） | 60 / 14（全 74 `ok`） | 0.0377（0） | 3 | 6 / 32 / 22 | `0.0000` / `-0.0032` / `[-0.0100, +0.0278]` |

- **観察（事実）:**
  - **動的 `bend` 配線率の劇的上昇:** CPPN のみの `fixed_interpreter` では 399 ペア中わずか `4` 件（**1.0%**）しか動的入力が `bend` へ接続されなかったのに対し、既存出力チャネルの転用が可能な `interp_coevolution` では **146/272（53.7%）**、CPPN 完全固定の `interp_only` でも **25/74（33.8%）** が動的 `bend` 配線へ到達し、生態系内の `|bend|` 中央値も `0.0513 → 0.1386`（2.7 倍）へ上昇した。
  - **個体レベルでの配線転用による RFT 異方推進の因果実証:** 対照配線リセット検定で、`interp_coevolution` の `P0.bend` 再配線系統では進化後 `rft=0.0121, iso=0.0006`（異方比 **21.33**, `bend=0.3108`）が既定配線へ戻すと `rft=0.0009, bend=0.0197`（`Δ=+0.0112`）へ崩壊し、また CPPN 完全固定の `interp_only` でも `P0.bend` 再配線のみで非屈曲始祖（`rft=iso=0.0100`, 異方比 `1.00`, `bend=0.0`）が `rft=0.0377, iso=0.0100`（異方比 **3.78**, `bend=1.0000`, `Δ=+0.0278`）へ転換される因果事例を確認した。
  - **高変位外れ値の正体分離と集団レベルの否定結果:** 一方、`interp_coevolution` の上位変位 `0.19〜0.21` 群はいずれも `iso=0.215〜0.217`（異方比 `0.88〜0.98`, 多くが `tank_unexpressed_only` で `Δ=0.0`）の出芽反動慣性ドリフトであり、RFT 連続遊泳ではなかった。全 3 条件とも `evolved_rft > 0.3` は **0 件** であり、発現ペア全体では改善（17 件 / 6 件）より悪化（47 件 / 22 件）が多く、`Δrft_disp` は中央値 `0.0`・平均 `-0.0032`、生態系内の繁殖回転も `fixed_interpreter (601) > interp_coevolution (491) > interp_only (471)`（かつ `interp_only` は 2/10 絶滅）となった。
- **解釈（観察との分離）と限界:**
  - `InterpreterGenome` の生態系統合により、CPPN 構造変異だけでは 1.0% に留まっていた「既存動的チャネルの `bend` への機能転用」が一気に 33.8〜53.7% へ開き、CPPN 固定下でも単一スロット再配線から異方比 3.78〜21.33 の RFT 屈曲推進が因果的に生じることが示された。
  - しかし 3 細胞・1 ヒンジ（ホタテガイ定理の 1 自由度上限）かつ 600 区間の緩やかな半平面環境（`poor=0.20` で静止生存可能）では、能動遊泳への方向性選択圧が弱く、`p=0.02` × 27 座位（特に `P0.bud` / `P0.reproduce` の破壊）の変異負荷が繁殖回転の低下（`601 → 491 → 471`）と `interp_only` の 2/10 絶滅として現れたと整合する。
  - **限界:** (1) 3 細胞 1 ヒンジ始祖・無性生殖・`poor=0.20` の単一レジーム（`slot_mutation_prob=0.02` のみ）での比較であり、4 細胞 2 ヒンジ以上の体節・強空間選択圧（例：`poor=0.0` の移動必須環境）・NEAT 交配還流・より低いスロット変異率での共進化優位は未検証、(2) 事後単離検定は生殖を止めた無資源水槽での遊泳能力測度であり、生態系内での `P0.reproduce` 再配線による繁殖戦略変化の因果分離は対象外である。
- **成果物と検証:**
  - `outputs\interpreter_ecology_step3c_v1\suite_summary.json`、`step3c_interpreter_comparison.png`（4 パネル比較図・視覚確認済み）、各条件の `paired_ablation.json`・`wiring_audits.json`、および全 30 run ディレクトリ（各 `final_genomes.json` 含む）。
  - `tests\test_interpreter_genome.py`（15 出力・27 座位・`schema_version=2`・`crossover_interpreter` 検証追加）および `tests\test_interpreter_ecology.py`（新規 5 件：Test A 変更前ゴールデン一致・Test B 既定 `InterpreterGenome` 軌道一致、バリデーションと複数始祖所有権、アクティブ変異＋独立再実行＋`final_genomes.json` 往復復元、スロット対応配線監査＋`tank_expressed`/`tank_unexpressed_only` 因果対照検定、2 seed スモーク＋由来ハッシュ＋プロット）。関連テスト 24 件通過、全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **872 passed**（回帰なし）。

---

## 案 3 Step 3-D（案 1）: 4 細胞 2 ヒンジ未配線始祖＋採餌枯渇移動圧生態系での 3 条件共進化比較

**状態:** 承認済み・実行済み（Step 3-D 完了；Step 3 全体は継続中。`simulation\` および既存ハーネス無変更。事前参照ゲート全通過、全 55 run［参照 25＋進化 30］＋独立再実行＋スナップショット／イベント完全一致観測リプレイ＋175 `ok` ペア単離 RFT 対照検定完走、`acceptance.passed=True`, `elapsed=1074.5s`）  
**問い:** Step 3-B/3-C で特定した「3 細胞 1 ヒンジ（ホタテガイ定理の 1 自由度上限）＋静止可能環境（`poor=0.20`）」のボトルネックに対し、コア物理・世界法則を変更せず **(a) 初期未配線の 4 細胞 2 ヒンジ直鎖始祖**（`bend` / `contraction` / `profile_logits` すべて 0 接続・0 バイアス、低速 2D 振動子＋回転生殖のみ）と **(b) 中央保護区＋外周採餌草原の枯渇移動圧マップ**（`16×16` 静的 `regen_map`）を導入したとき、(1) まず非変異の手組 4 細胞 RFT スイマーが同一環境で `axial_only` 対照および静止始祖を明確に上回る生態優位（事前ゲート）を持つか、(2) 3 つの同一条件対照（`four_cell_coevolution`［CPPN＋Interp, RFT］・`four_cell_fixed_interpreter`［CPPN のみ, RFT］・`four_cell_axial_only`［CPPN＋Interp, ヒンジ/RFT 無効］、各 `10 seed × 1000 区間`, `slot_mutation_prob=0.005`）で、RFT 屈曲遊泳が自律的に選択・獲得されるか。  
**証拠レベル:** 事前生態ゲート付き 10 seed 自律進化 3 条件比較＋重複排除済み事後単離 RFT 対照・配線リセット因果検定（生態環境が RFT 遊泳を報いることの検証、および 1000 区間・無性点変異／構造変異下での 4 細胞形態維持・弱 RFT 推進創発・強遊泳未達の観測。Step 3-C との複数パラメータ同時変更を含むため因果比較は Step 3-D 内の 3 条件間に限定し、強遊泳の集団的創発や OEE の証拠とはしない）。

### 実験契約（`simulation\`・既存ハーネス無変更、`experiments\shared_lifecycle\four_cell_grazing_evolution.py`）

- **4 細胞 2 ヒンジ初期未配線始祖（`minimal_four_cell_bending_founder_genome`）:** `22 -> 15`・`14` 接続。単一種細胞から 2 区間で 4 細胞 2 ヒンジ直鎖 `(-2,0)-(-1,0)-(0,0)-(+1,0)`（全幹細胞 `profile=0`）へ発生し、低速 2D 状態振動子（`omega=0.25, gain=1.60`）と回転生殖（`reproduce_gate` bias `1.0`）のみを備える。`bend`（node 36）・`contraction`（node 29）・`child_profile_logits`（nodes 33..35）はすべて入力辺 0・バイアス 0、単離 RFT 変位 `0.0000`。
- **事前参照スイマー（`make_reproducing_four_cell_swimmer_reference`）:** Step 3-A Part A の `bending_swimmer_forager_genome` に同一の回転生殖のみを追加した `ref_3tissue` と、さらに `profile_logits` 分化接続 `(38->34),(39->35)` とバイアスのみを除去した `ref_all_stem`（3 組織世界ルールのまま全幹細胞）を用いる。
- **中央保護区＋外周採餌草原マップ（静的 `regen_map`）:** `16×16`（`cell_size=0.5`, `capacity=3.0`, `diffusion_rate=0.0`, `max_intake=3.0`, `initial_fill=1.0`）、中央 `6×6` 保護区 `regen=0.85`・外周草原 `regen=0.25`（静的マップのため継承 `switch_interval` は未使用）。`maintenance_cost=0.35`, `bend_cost_rate=0.02`, `bud_cost=1.0`, `reproduce_cost=2.0`, `reproduce_min_energy=4.0`, `SeparationConfig(1.0, 0.0)`, `max_age=120`, `max_cells=80`, `interpreter_slot_mutation_prob=0.005`。
- **検証・観測契約:**
  - 全参照 25 run＋進化 30 run について `verify_replay=True` で独立再実行一致を検証し、さらに `run_observation_replay` で `final_snapshot.json` と `events.json` の双方の完全一致を確認した上で保護区／草原／枠外滞在率およびエージェント単位 2 ヒンジ維持率（`axial_only` は物理ヒンジ生成を抑止するため、活性物理ヒンジ数と結合トポロジ 2 ヒンジ数 $\sum \deg(\deg-1)/2 \ge 2$ の双方を計測）を集計する。
  - 最終生存 `(genome, interpreter)` のユニークペアを重複排除して `run_paired_interpreter_ablation`（標準 RFT 水槽 `axial_only=False`）へかけ、条件間因果比較には `evolved_arm.rft_disp` および `rft_disp - iso_disp` を、条件内 Interpreter 配線因果には `tank_expressed` ペアの `delta_rft_disp`（`evolved_arm - default_arm`）を用いる。

### 実行結果（`outputs\four_cell_grazing_step3d_v1`）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.four_cell_grazing_evolution --out-dir outputs\four_cell_grazing_step3d_v1 --steps 1000 --timeout 180`（再実行時は別の空の出力先を指定）。
- **技術的検証:** `acceptance.passed=True`, `analytical_drift_status=passed`（等方 2D 解析解最大残差 `2.82e-15`）、全 55 run が `status=completed`（失敗 0・タイムアウト 0）・独立再実行完全一致・観測リプレイ完全一致（`snapshot_parity_exact=True` & `events_parity_exact=True`）・`non_stem_agent_births == 0`・保存誤差 $\le 10^{-9}$。

#### 事前参照ゲート（タンク検定＋5 seed × 1000 区間・無変異生態ベンチマーク）

| 参照個体 | 単離 RFT 変位 | 単離 RFT−Iso | 平均出生数 | 平均 Cell 数 | 草原滞在率 | 2H トポロジ区間率 |
|---|---:|---:|---:|---:|---:|---:|
| `founder_stationary`（未配線始祖） | 0.0000 | 0.0000 | 332.0 | 29.0 | 0.724 | 0.859 |
| `ref_all_stem_rft`（全幹スイマー・RFT） | **0.4042** | **0.4042** | **419.0** | **38.5** | **0.782** | 0.860 |
| `ref_all_stem_axial`（全幹スイマー・軸のみ） | — | — | 320.0 | 27.8 | 0.707 | 0.805 |
| `ref_3tissue_rft`（3 組織スイマー・RFT） | **0.6364** | **0.6364** | **253.0** | **34.7** | **0.782** | 0.992 |
| `ref_3tissue_axial`（3 組織スイマー・軸のみ） | 0.0000 | 0.0000 | 224.0 | 25.1 | 0.708 | 0.669 |

#### 自律進化 3 条件比較（10 seed `0..9` × 1000 区間, `slot_mutation_prob=0.005`）

| 条件 | 生存 | 出生中央値（平均） | 平均 Cell 数 | 草原滞在率 | 2H トポロジ区間率 | 単離 `ok` ペア | 生 RFT 中央値 / 最大（`>0.3`） | 純 RFT（`iso<=1e-6`）`>0.005` / `>0.02` / 最大 | 加重 `RFT−Iso` 平均 | 発現 `ΔRFT` 中央値（改善/中立/悪化） |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---|
| `four_cell_coevolution` | **7/10** | **215.5**（214.6） | **17.03** | 0.663 | **0.451** | 66 | 0.0000 / 0.1887（0） | **17/59** / **11** / 0.0407 | **+0.0058** | 0.0000（7 / 30 / 3） |
| `four_cell_fixed_interpreter` | 5/10 | **215.5**（216.9） | **17.04** | **0.673** | 0.388 | 68 | 0.0028 / 0.2029（0） | 3/33 / 0 / 0.0096 | -0.0013 | — |
| `four_cell_axial_only` | 6/10 | 153.0（168.4） | 14.42 | 0.647 | 0.420 | 41 | 0.0000 / 0.1028（0） | 1/36 / 1 / 0.0461 | -0.0117 | 0.0000（4 / 10 / 5） |

- **観察（事実）:**
  - **事前生態ゲートの明確な通過:** 非変異参照では `ref_all_stem_rft` が `ref_all_stem_axial` を出生数 **+30.9%**（`419.0 vs 320.0`）・平均 Cell 数 **+38.3%**（`38.5 vs 27.8`）・草原滞在率（`0.782 vs 0.707`）で上回り、静止始祖（`332.0`）も上回った。`ref_3tissue_rft` も `ref_3tissue_axial` を出生数・平均 Cell 数・草原滞在率で上回り、本生態環境が実際に RFT 屈曲遊泳に明確な繁殖優位を与えることが検証された。
  - **進化条件での生態差（対 `axial_only`）:** 1000 区間の自律進化でも、同 seed ペア差で `four_cell_coevolution`（平均出生 `+46.2`, 7/10 seed で優位）および `four_cell_fixed_interpreter`（平均出生 `+48.5`, 8/10 seed で優位、草原滞在率 9/10 seed で優位）が `four_cell_axial_only` を上回った。
  - **強 RFT 遊泳は未達（0/175 ペア）かつ最大生変位は 3 細胞遅延出芽ドリフト:** 事後単離検定 175 `ok` ペア全体で参照スイマー級（`rft_disp > 0.30`）は **0 件**だった。各条件の最大生変位（`0.1887`, `0.2029`, `0.1028`）はいずれも `final_cells=3` かつ `iso_disp >= rft_disp`（`rft - iso <= 0`）の遅延出芽に伴う重心変位であり、RFT 遊泳ではない。
  - **純整定後 RFT 推進（`iso_disp <= 1e-6`）の微弱な共進化シグナル:** 等方ドリフトゼロの純整定後ペアに絞ると、`four_cell_coevolution` では **17/59** ペアが `rft_disp > 0.005`（**11** ペアが `> 0.02`, 4 細胞生存ペア **24** 件, 異方比 `> 1.5` が **23** 件, 加重 `RFT−Iso = +0.0058`）となり、特に seed 9 の 4 細胞系統は `bend_post=0.8995`, `rft=0.036〜0.041`, `iso=0.0000`, `delta_rft=+0.012〜+0.016` と Interpreter 再配線が純 RFT 推進を因果的に押し上げていた。これに対し `four_cell_fixed_interpreter` は `3/33`（`>0.02` は 0 件, 4 細胞 9 件）、`four_cell_axial_only` は `1/36`（4 細胞 7 件, 加重 `RFT−Iso = -0.0117`）だった。
  - **4 細胞 2 ヒンジ形態の急速な退行:** 無変異 `founder_stationary` では 2 ヒンジ維持率が **85.9%** だったのに対し、変異あり 3 条件では **38.8〜45.1%** へ半減し、1000 区間最終時点の生存ペアの大半は 1〜3 細胞体へ縮小した（`coevolution`: 1c×26, 2c×9, 3c×7, 4c×24；`fixed_interpreter`: 1c×15, 2c×12, 3c×32, 4c×9；`axial_only`: 1c×24, 2c×6, 3c×4, 4c×7）。
- **解釈（観察との分離）と限界:**
  - **本実験で切り分けられたこと:** 「環境が RFT 遊泳に報いていなかったから進化しなかった」という仮説は事前生態ゲート通過（`419 vs 320`）により棄却された。4 細胞 2 ヒンジ始祖と RFT 有利な採餌枯渇環境を揃えてもなお、1000 区間（中央値 `12.5〜14.0` 世代・平均 `14〜17` 細胞の小集団・無性点変異＋構造変異）では参照級の位相差進行波スイマー（`>0.30`）は成立しなかった。
  - **残るボトルネックに関する仮説:** (1) 4 細胞 2 ヒンジ発生回路（`h_at_0`/`h_at_m1`）はランダム CPPN 変異に対して脆弱であり、かつ保護区内では 1〜3 細胞体の方が維持費・出芽費が軽く短期的に繁殖しやすいため、進行波が揃う前に 2 ヒンジ体節自体が過半数で失われる（形態維持ボトルネック）、(2) 2 ヒンジの空間位相差（`dev_x` 依存の `state[0]/state[1] → bend` 結合）は複数変異ステップを要する一方、本レジームの実効世代数（12〜14 世代）と集団サイズ（~17 細胞）では探索予算が不足している、(3) 進化 RFT 2 条件が `axial_only` を出生数で上回った要因には、純 RFT 推進（最大 `0.04`）だけでなく、受動ヒンジ弾性や局所屈曲姿勢による過密・`birth_overlap` 緩和が混在している可能性がある（本実験では分離していない）。
  - **限界:** (1) 無性生殖（NEAT 交配・種分化なし）・`max_cells=80`・1000 区間・1 種類の変異率設定での検証であり、NEAT 交配還流・より大規模/長期の進化・あるいは 1〜3 細胞への縮小が不利になる物理・生態条件での強遊泳創発可否は未検証、(2) 中立ドリフト対照（無選択生態）は含まないため、`bend` 活性率（93〜99%）自体は記述指標に留まる。
- **成果物と検証:**
  - `outputs\four_cell_grazing_step3d_v1\summary.json`、`README.md`、`four_cell_grazing_comparison.png`（4 パネル比較図・視覚確認済み）、各条件の `ablation_records.json`、および全 55 run ディレクトリ。
  - `tests\test_four_cell_grazing_evolution.py`（新規 8 件：4 細胞 2 ヒンジ始祖発生・振動・採餌生態下の子孫発生と遺伝再発生、保護区／草原マップと設定検証、明示 Interpreter 配線アブレーション、参照スイマータンクゲートと全幹派生検証、エージェント別 2 ヒンジ計数、全 10 失敗モードの純単体拒否、`timeout_seconds=1e-9` 統合拒否、3 条件短縮スモーク＋独立再実行・観測リプレイ完全一致・成果物検証）。全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **880 passed**（回帰なし）。

---

## 戦略 D 生態系トラック スライス 1: マルチニッチ長期共進化（2 栄養段階クロスフィーディング・動的土壌・3 組織分化・InterpreterGenome）

**状態:** 承認済み・実行済み（案 1 により `outputs\multiniche_longrun_slice1_v1` の `17/18` 検証通過・`acceptance.passed=False`［決定論的 `overlap_limit` 1 件］を隠さずそのまま確定記録；二層ハイブリッド戦略［戦略 D］生態系トラック第 1 スライス完了）  
**問い:** 既存の多ニッチ環境機構（`ByproductConfig` 2 栄養段階クロスフィーディング＋`SoilFertilityConfig` 動的土壌モザイク）と、3 組織発生分化・粗視化関節曲げ・純線形 RFT（`tissue_bending=True`）および `InterpreterGenome`（15 出力・27 変異座位）を、1,000 区間上限を opt-in 解放した `2,500` 区間・`max_cells=128` の長期自律生態で同時稼働させたとき、(1) 2 栄養段階（Type 0 / Type 1）の長期共存と rarefaction 統制下の遺伝／Interpreter 多様性が維持されるか、(2) Type 0 / Type 1 間で 27 座位 Interpreter 分化や単離再発生形態（Tank B）の乖離・環境センシング到達・RFT 推進が生じるか。  
**証拠レベル:** 3 条件 × 6 seed × 2,500 区間（18 本＋全件独立リプレイ、うち 17/18 完走検証・1 本は決定論的 `overlap_limit` で除外）＋重複排除済み二重単離再発生アッセイ（Tank A / Tank B、1,113 ユニーク腕束）。**因果主張の範囲限定:** 本実験は 3 条件設計（エネルギー等価な第 4 対照なし）であり、`multiniche_coevolution` と `single_resource_coevolution` の比較は **「共有動的土壌アリーナ上での 2 栄養段階クロスフィーディング（Pool B 経由の代謝エネルギー再利用、および `excretion=0.0` 対照における `metabolism_mutation_prob=0.02` 由来の中立／有害な代謝フリップ負荷を含む）」** の複合効果として解釈する。強 RFT 遊泳の創発や OEE の証拠とはしない。

### 基盤・ランナーの opt-in 拡張契約（後方互換・ゴールデン完全一致）

- **コア観察上限の opt-in 拡張（`simulation\shared_lifecycle.py`）:** `SharedLifecycleWorld.__init__` にキーワード専用 `max_control_intervals: int = 1000`（`_require_positive_int` で検証）を追加し、`step()` の `if self.time >= self.max_control_intervals:` で上限を判定する。観察予算は実行メタデータであり **`snapshot()` には含めない**（`1000` と `2500` の World は共通時刻 `t <= 1000` で完全に同一の `snapshot()` を返し、Step 3-C ゴールデン SHA-256 ダイジェストとビット単位一致する）。
- **生態系ランナーの長期対応・軽量イベント保存・リプレイ計測（`experiments\shared_lifecycle\ecology.py`）:**
  - `_execute_world` および `run_single_ecology` に opt-in `max_control_intervals: int = 1000`（`control_steps <= max_control_intervals` を検証、`exec_kwargs` 経由で独立リプレイにも同一上限を渡す）を追加し、既定 `1000` と異なる場合のみ `metadata["max_control_intervals"]` へ記録する。
  - `verify_replay` 実行時の所要時間を `summary["replay_elapsed_seconds"]`（未実行時は `None`）として返却する。
  - `run_single_ecology` 専用に opt-in `compact_events: bool = False` を追加した。`False`（既定）時は従来どおり全件 `events.json` を書き出し `metadata.json` キーを一切変えない。`True` 時もメモリ上の `world.events` 全件でクロスチェックおよび `replay_world.events == world.events` を検証した上で、ディスクへは `bud` / `agent_birth` の `reserved` / `rejected` を除いた確定ライフサイクル事象を **`events_lifecycle.json`**（不完全な `events.json` は出力しない）へ、全 `(event, status, reason)` 集計と `total_events` を **`events_summary.json`** へ書き出し、`metadata["compact_events"] = True` を記録する。
- **単離タンク拡張と決定論的並列アッセイ（`experiments\shared_lifecycle\interpreter_ecology_evolution.py`, `experiments\shared_lifecycle\multiniche_longrun_evolution.py`）:**
  - `_run_single_isolated_tank_interp` に後方互換な opt-in 引数（`resource_config`, `initial_energy`, `energy_max`, `cost_config`, `death_config`, `separation_config`, `bond_energy_transfer_rate`, `deadline`）と返却キー（`peak_cells`, `final_profile_counts`, `cell_deaths`, `hit_cell_cap`, `hit_bud_energy_limit`［`event == "bud"` かつ `reason == "energy_limit"` のみ計上、`reproduce` 拒否は除外］, `max_abs_coord`）を追加した。
  - 事後解析は `--assay-workers`（既定 `1` で直列）を受け取り、`> 1` 時は既存の `experiments\body_observation\parallel_trials.py`（Windows Job Object 収容の常駐ワーカープール）を再利用して独立なユニーク `(genome_hash, interpreter_hash)` の Tank A/B 腕束のみを並列計算する。決定論テストで `workers=1` と `workers=2` の `acceptance`・`conditions`・`developmental_assays.json` 完全一致を確認した。

### スライス 1 実験契約（`experiments\shared_lifecycle\multiniche_longrun_evolution.py`）

- **始祖・物理・構造変異天井:** Step 3-B/3-C 共通の 3 細胞 1 ヒンジ未配線始祖 `minimal_hinged_bending_founder_genome()`（`22 -> 15`）。純線形 RFT（`dt=0.01, drag=0.20, bond_normal_drag=6.0, quadratic_drag=0.0, spring_stiffness=10.0, repulsion_stiffness=100.0, max_strain=0.20, max_overlap=0.35, max_bond_ratio=2.2, max_speed=15.0, max_cells=128`）。変異は `MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)`、`StructuralMutationConfig(0.10, 0.10, max_hidden=6, max_connections=36, add_weight_range=1.0)`、`metabolism_mutation_prob=0.02`。
- **共有多ニッチ環境:** `9×9`（`cell_size=1.2, capacity=4.5, regen_per_interval=0.60, max_intake_per_cell=1.5, initial_fill=1.0, diffusion_rate=0.05`）、`SoilFertilityConfig(initial=1.0, baseline=1.0, min=0.30, max=2.0, corpse_fertility_gain=0.40, harvest_depletion_rate=0.02, relaxation_rate=0.01)`、`ByproductConfig(capacity=3.5, initial_fill=0.0, excretion_fraction=0.80 or 0.0, diffusion_rate=0.10, decay_rate=0.003)`。コスト・ライフサイクルは `EnergyCostConfig(maint=0.40, c=0.10, b=0.10, bud=1.0, rep=2.0, rep_min=4.0)`、`E0=4.5, Emax=8.0, bond_energy_transfer_rate=0.2`、`DeathConfig(kill_at_zero_energy=True, max_age=80, corpse_return_fraction=0.0)`、`SeparationConfig(1.5, 0.8)`。
- **3 条件 × 6 seed (`0..5`) × 2,500 区間（`timeout_seconds=300.0`、全条件で明示 `InterpreterGenome.default(raw_size=15, include_reproduce=True)`・`save_final_genomes=True`・`compact_events=True`・`verify_replay=True`）:**
  1. `multiniche_coevolution`: `excretion_fraction=0.80`, `interpreter_slot_mutation_prob=0.005`
  2. `single_resource_coevolution`: `excretion_fraction=0.0`, `interpreter_slot_mutation_prob=0.005`
  3. `multiniche_fixed_interpreter`: `excretion_fraction=0.80`, `interpreter_slot_mutation_prob=0.0`
- **二重単離再発生アッセイ（120 区間, `assay_max_cells=32`, `metabolism_type=0`, `reproduce_min_energy=1e9`, `SeparationConfig(1.5, 0.0)`, `genome_hash` キャッシュ, `interp==default` 恒等ショートカット）:**
  - **Tank A（無給餌固定予算 RFT＋等方対照＋配線リセット）:** `capacity=0`, `E0=Emax=28.0`, `maint=0.025, c=b=0.01`, `max_age=None`。RFT と等方（2D 解析解残差 $\le 10^{-9}$、0 評価ペア時は `not_evaluated` でスイート不合格）＋既定配線リセットを実行。
  - **Tank B（均一生態給餌・主形態指標）:** 32 細胞鎖が格子端に接触しない均一 **`95×95` 格子**（`cell_size=1.2`、`±57.0` ワールド単位；`capacity=regen=4.5, initial_fill=1.0, max_intake=1.5, diffusion=0.0`、土壌・副産物なし）、生態系同一の `E0=4.5, Emax=8.0, maint=0.40, c=b=0.10, bud=1.0, bond_energy_transfer_rate=0.2` と餓死則。**老化寿命の選定理由:** 生殖停止（`reproduce_min_energy=1e9`）かつ `assay_steps=120` 下で `max_age=80` を課すと始祖（`t=80..82`）を含む全有限体個体が `t=120` 前に老化絶滅するため、Tank B は正式に `assay_tank_b_max_age=None`（`kill_at_zero_energy=True`）とし、生態系 18 本の `max_age=80` は厳守した。
- **監査・厳格ゲート:** `BENDING_TISSUE_PRESETS` 由来の物理動作可能 `(profile, slot)` 規則（`can_bud` / `can_contract` / `max_bend_angle > 0` / `pid == 0`）上で直接および `state[0..3]` 固定点展開による状態媒介の環境入力 `{18,19,20}`・内部エネルギー `{21}` 到達率を分離集計。27 座位要素単位 Hamming 距離（within-T0 / within-T1 / between-T0-T1）および厳密超幾何 rarefaction（`k=10`）を per-seed 中央値［IQR］で報告。18 本すべてが `completed`・`2500` 区間・`replay_exact_match=True`・`non_stem_agent_births == 0`・保存誤差 $\le 10^{-9}$・`single_resource` の Pool B ゼロ不変量・全条件等方残差ゲートを満たさない限り `acceptance.passed=False` とし、失敗ランは集計・アッセイから除外する。

### Stage-0 パイロットゲートと本番実行結果（`outputs\multiniche_longrun_slice1_v1`）

- **Stage-0 パイロットゲート検証:** 初回単スレッド実行（`outputs\multiniche_longrun_slice1_pilot_s0`, `multiniche_coevolution` seed 0）では本試行 `123.37 s`・独立リプレイ `135.96 s`（`replay_exact_match=True`）・保存誤差 `1.97e-10 / 3.39e-10`（$\le 5\times 10^{-10}$）・生存 `63` cells（T0=`30`, T1=`8`）・ディスク `28.40 MiB` はすべて通過した一方、38 ペア（うち 10 ペアが Tank B で 32 細胞到達）の単スレッド解析が `110.24 s`（18 本外挿 `33.07 min > 20.0 min`）かつ旧 `65×65` 格子で `max_abs_coord=42.90` を記録し停止した。案 B（`--assay-workers 6` 決定論並列化）＋Tank B `95×95` 拡大を導入した再検証（`outputs\multiniche_longrun_slice1_pilot_s0_recheck_w6`）で **`analysis_elapsed=24.90 s`（18 本外挿 `7.47 min <= 20.0 min`）・`tank_b_max_abs_coord=50.61 < 55.8`（端非接触）・`pilot_gate.passed=True`** を確認した上で本番へ進んだ。
- **本番実行コマンド:** `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.multiniche_longrun_evolution --out-dir outputs\multiniche_longrun_slice1_v1 --evolution-steps 2500 --timeout-seconds 300.0 --assay-workers 6`（本試行 `1,112.2 s`＋独立リプレイ `1,146.2 s`＋6 ワーカー並列アッセイ `276.7 s`［1,113 束］＝計約 `42.2 分`、ディスク `384.7 MiB`）。
- **技術的検証と 1 件の決定論的失敗（`acceptance.passed=False`, `17/18` 検証通過）:**
  - 全 **18/18** ランで `replay_exact_match=True`・タイムアウト `0`・`non_stem_agent_births == 0`・保存誤差最大 `resource=2.15e-10` / `cell=3.39e-10`（全件 $\le 10^{-9}$）。`single_resource_coevolution` 全 6/6 本で `cumulative_intake_b == 0.0`・`type1_parent_births == 0`・`metabolism_1_to_0 == 0`。
  - 全 3 条件で Tank A 等方 2D 解析解残差ゲート通過（最大 `4.01e-15`, 計 429 `ok` ペア）。全 17 検証ランで Tank B `95×95` 端非接触（最大 `max_abs_coord=50.61 < 55.8`）、`max_cells=128` 飽和率 `0.0%`（peak `83..91`）、`max_connections=36` 到達率 `0.0%`。
  - **失敗ラン詳細（除外済み）:** `multiniche_fixed_interpreter` seed 2 が区間 **`570`**（`t=57.04`）で `PhysicsFailure: overlap_limit (after): cell-000465, cell-000466` により決定論的停止（独立リプレイ完全一致、保存誤差 $\le 1.70\times 10^{-11}$）。`agent-000254` 内の結合ペア `cell-000465`（Profile 0 幹、`vel=[+1.22, -0.56]`）と `cell-000466`（Profile 2 硬骨格 `stiffness=30, bend_stiffness=20`、`vel=[-1.09, +0.56]`）が相対速度 `~2.57` で正面衝突して `max_overlap=0.35` を超過した物理安定性上限のヒットである（併せて Tank A でも `multiniche_coevolution/seed_4` の default 腕 1/295 ペアのみ `overlap_limit`）。本失敗は隠蔽・差し替えせず `acceptance.passed=False` としてそのまま記録し、`multiniche_fixed_interpreter` の比較統計は検証通過 `n=5`（生存 `n=4`；seed 1 は区間 `309` で絶滅）で集計した（`single_resource_coevolution` seed 4 は区間 `579` で絶滅のため生存 `n=5`）。

#### 条件別結果（検証通過ランの per-seed 中央値［IQR］、`outputs\multiniche_longrun_slice1_v1`）

| 指標 | `multiniche_coevolution` (verified 6/6) | `single_resource_coevolution` (verified 6/6) | `multiniche_fixed_interpreter` (verified 5/6) |
|---|---|---|---|
| 生存 / 最終 2 栄養共存 | **6/6 / 6/6** | 5/6 / 0/6 | 4/5 / 4/5 |
| 共存区間数（/2500） | **2,209.0** [307.2] | 137.0 [60.0] | 1,975.0 [491.0] |
| 最終 T0 / T1 Agent 数 | 34.0 [15.0] / **12.5** [8.0] | 28.5 [4.8] / 0.0 [0.0] | 36.0 [14.0] / **13.0** [8.0] |
| 出生数 / 最大世代 | **2,877.0** [768.5] / 56.5 | 1,554.5 [1,031.8] / 43.0 | 2,932.0 [928.0] / 62.0 |
| `structural_attempts_blocked` / `max_hidden=6` 率 | 53.0 [17.8] / 66.9% | 4.5 [12.0] / 3.1% | 55.0 [65.0] / 64.4% |
| Rarefied Genomes / Interps (`k=10`) | 10.00 / **6.67** [1.15] (n=6) | 10.00 / 4.45 [0.99] (n=5) | 10.00 / 1.00 [0.00] (n=4) |
| 27 座位 Hamming（`between` / `w0` / `w1`） | **2.90** [0.59] / 2.58 / 1.68 (n=6) | N/A / 1.72 / N/A (n=5) | 0.00 / 0.00 / 0.00 (n=4) |
| Tank B `dev_cells`（全体 / T0 / T1） | **11.47** [8.43] / **10.50** / **3.99** (n=6) | 9.12 [7.90] / 9.12 / N/A (n=5) | 7.92 [13.50] / 7.06 / 7.65 (n=4) |
| Tank B `dev_hinges` / `non_stem` 細胞数 | **9.76** [7.90] / 0.18 [0.12] | 8.31 [7.97] / 0.17 [0.51] | 6.53 [13.14] / **0.58** [1.10] |
| Operable Env センシング `{18..20}`（direct / med.） | 0.062 / 0.062（max `0.500`） | 0.000 / 0.000（max `1.000`） | 0.208 / **0.342**（max `1.000`） |
| Operable Energy `{21}`（med.） / 動的 `bend` 率 | 0.000（max `1.000`） / **0.301** | 0.103（max `1.000`） / 0.000 | 0.000（max `1.000`） / 0.008 |
| Tank A 生 `rft_disp` 中央値 / 最大（純 `rft-iso` 最大） | 0.0153 / 0.2428（**+0.0440**） | 0.0088 / 0.0329 | 0.0061 / 0.2088 |

- **観察（事実）:**
  - **2 栄養段階の長期共存と回転数:** `multiniche_coevolution` は 6/6 全 seed で最終時点まで 2 栄養段階共存を維持し（中央値 `2,209/2,500` 区間、Type 1 親由来出生 `476.5`, Pool B 累計摂取 `12,398.4`）、`single_resource_coevolution`（0/6 最終共存、出生 `1,554.5`）を大きく上回った。`multiniche_fixed_interpreter` も検証通過 5 本中 4 本で共存を維持した（中央値 `1,975` 区間、出生 `2,932`）。
  - **Rarefaction 統制下の Interpreter 多様性と 27 座位ニッチ差:** `k=10` rarefaction でも `multiniche_coevolution` は `6.67` [IQR 1.15] のユニーク Interpreter を維持し、`single_resource_coevolution`（`4.45` [0.99]）を上回った。`multiniche_coevolution` 6 seed の 27 座位 Hamming 距離は中央値 `between=2.90` > `within_t0=2.58` > `within_t1=1.68` であり、個別には **3/6 seed**（seed 0: `2.84 vs 2.52/1.25`、seed 1: `4.49 vs 3.27/1.56`、seed 4: `2.69 vs 2.30/2.53`）で `between > max(w0, w1)` となった一方、残り 3 seed（seed 2, 3, 5）では `between <= max(w0, w1)` だった。
  - **Tank B における多細胞再発生と T0/T1 規模差、および非幹組織分化の低さ:** 生態系内では `mean_cells_per_agent` が `1.6〜2` 程度である一方、給餌単離 Tank B（`max_age=None`）では全 3 条件で大型多細胞鎖が発生した（`dev_cells` 中央値 `11.47 / 9.12 / 7.92`、32 細胞 cap 到達率 `28.1% / 15.4% / 21.1%`）。`multiniche_coevolution` では 5/6 seed で Type 0 の方が Type 1 より大型（中央値 `10.50 vs 3.99` 細胞、seed 2 のみ `8.71 vs 17.94` で逆転）だったのに対し、`multiniche_fixed_interpreter` では T0/T1 差がほぼなかった（`7.06 vs 7.65`）。一方、Tank B での非幹細胞数（Profile 1/2）は全条件で依然低く（中央値 `0.18 / 0.17 / 0.58` 細胞、非幹細胞を含む個体割合 `6.5% / 17.2% / 16.6%`）、発生体の大半は幹細胞（Profile 0）鎖に留まった。
  - **Operable センシング到達と動的 `bend`:** `multiniche_fixed_interpreter` では外部環境入力 `{18..20}` の到達率が `direct=0.208` → `state_mediated=0.342` へ増加し、状態媒介経路が実際に獲得された。`multiniche_coevolution` では外部環境到達が中央値 `0.062`（seed 2 で `0.500`）・内部エネルギー `{21}` は seed 0 のみ `1.000` だった一方、動的 `bend` 配線率は `0.301`（`fixed=0.008`, `single_resource=0.000`）と最も高かった。
  - **Tank A における強 RFT 遊泳は 0 件:** 429 `ok` ペア全体で強遊泳（`rft_disp > 0.30`）は **0 件**だった。生変位上位（`0.2428`, `0.2088`, `0.1904`）はいずれも `iso_disp >= rft_disp` の 3 細胞出芽反動ドリフトであり、正味 RFT 推進（`rft - iso`）は `multiniche_coevolution` seed 1 の `+0.0440`（`rft=0.0443, iso=0.00037, aniso=121×`, 3 細胞 1 ヒンジ）が最大（`net > 0.01` 計 12 ペア）だった。
- **解釈（観察との分離）と限界:**
  - **因果帰属の厳密な範囲:** `multiniche_coevolution` が `single_resource_coevolution` より高い出生数・生存率・rarefied Interpreter 多様性を示した結果は、Pool B による代謝エネルギー再利用（系全体の利用可能エネルギー増＋集団サイズ増）と `single_resource` 側で `metabolism_mutation_prob=0.02` により生まれた Type 1 が餓死する変異負荷の双方が混在する **「2 栄養段階クロスフィーディング効果（エネルギー再利用・変異負荷込み）」** であり、エネルギー等価条件での純粋なニッチ数単独効果とは区別する。
  - **ニッチ間分化の解釈:** `between > max(w0, w1)` が 3/6 seed、Tank B での T0 > T1 体サイズ差が 5/6 seed で観察されたことは、2 栄養段階共存下での系統構造化・系譜分岐を示唆するが、無性系譜の創始者効果／遺伝的浮動（Type 1 が少ない創始クローンから増幅される構造）とニッチ特異的適応選択の寄与は本実験の 3 条件だけでは分離していない。
  - **形態・行動面の限界:** (1) `max_connections=36` は全件 0% 到達で余裕があった一方、`max_hidden=6` は multiniche 条件で中央値 `64〜67%` が上限に達して `structural_attempts_blocked`（中央値 `53〜55`）が発生している。(2) 非幹組織分化（Profile 1/2）の維持率が低く、強 RFT 遊泳も 0 件であるため、本アリーナでは移動推進や体細胞器官分化に対する選択圧が弱い。(3) `multiniche_fixed_interpreter` seed 2 の `overlap_limit`（1/18 本）が示すとおり、Profile 2 硬骨格（`stiffness=30, bend_stiffness=20`）を含む 2,500 区間長期実行では `dt=0.01` でまれに決定論的物理上限へ到達する（次段で長期実行や接触相互作用を拡張する際は `dt=0.005` 化または剛性・衝突安定域の再確認が必要）。
- **成果物と検証:**
  - 本番 `outputs\multiniche_longrun_slice1_v1\`: `suite_manifest.json`、`suite_summary.json`、`developmental_assays.json`、`multiniche_longrun_comparison.png`（4 パネル比較図・視覚確認済み）、`README.md`、全 18 ラン（`runs/<condition>/seed_<k>/`：`run_record.json`, `events_lifecycle.json`, `events_summary.json`, `metrics.csv/npz`, `lineage.json`, `final_snapshot.json`, `final_genomes.json`, `metadata.json`, `developmental_assay.json`；seed 2 のみ `failure.json` 含む）。
  - パイロット保全: `outputs\multiniche_longrun_slice1_pilot_s0\` および並列・`95×95` 再検証 `outputs\multiniche_longrun_slice1_pilot_s0_recheck_w6\`。
  - テスト: `tests\test_shared_lifecycle.py`（opt-in `max_control_intervals`・`snapshot()` 非変更、`run_single_ecology` 長期通過・`compact_events` 完全一致・`replay_elapsed_seconds`）、`tests\test_interpreter_ecology.py`（`_run_single_isolated_tank_interp` 拡張・`hit_bud_energy_limit`・`deadline`、Step 3-C ゴールデン SHA-256 完全一致）、`tests\test_multiniche_longrun.py`（設定検証、operable スロット・直接／state 媒介センシング分離、27 座位 Hamming・厳密超幾何 rarefaction、Tank A/B 単体・`95×95` 端非接触・配線リセット・0 評価ペア不合格ゲート、3 条件スモーク・`--analyze-only`・改ざん拒否、`assay_workers=1` vs `2` 完全一致）。最終全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **889 passed, 1 skipped**（回帰なし）。

---

## 戦略 D 生態系トラック スライス 2: 能力連動維持コスト（`CapabilityCostConfig`）と自律生殖細胞・体細胞分化

**状態:** 承認済み・完了（`outputs\capability_cost_slice2_v1`, `24/24` 全本検証通過・`acceptance.passed=True`；二層ハイブリッド戦略［戦略 D］生態系トラック第 2 スライス完了）  
**問い:** Profile ID のハードコードではなく細胞が保持する能力（生殖・出芽・駆動能）から維持コストを算出する `CapabilityCostConfig`（純粋な能力連動維持のみ、`λ=0`）を共有生態系へ opt-in 導入したとき、(1) 均一維持コスト対照（始祖 `P0` 同額 `0.585`）および均質組織対照（`homogeneous_tissue=True`）と比べて、自律進化下で非幹細胞（`P1` 筋肉・`P2` 骨格）を含む生殖細胞–体細胞分化と結合介在エネルギー輸送が成立・維持されるか、(2) `InterpreterGenome` 共進化が分化ボディプランの形成・安定化に因果的寄与を持つか。  
**証拠レベル:** 4 条件 × 6 seed × 2,000 区間（全 24 本完走＋全 24 本独立リプレイ完全一致＋毎区間／累計維持費会計検証）＋重複排除済み二重単離再発生アッセイ（Tank A 1,466 腕＋Tank B 1,466 腕＝計 2,932 腕、物理失敗 0 件）。**設計の誠実性・因果主張の境界:** (a) 能力重み `(0.12, 0.35, 0.05, 0.10)` および駆動項 `max_strain + max_bend_angle` は**設計者が選定した一様物理重み**であり、「恣意性ゼロ」とは主張しない（Profile ID 依存の排除と重みの較正選択は区別する）。(b) `uniform_coevolution` は始祖 `P0` と同額の `0.585` に合わせたため、非幹細胞（`P1=0.250, P2=0.170 <= 0.585`）が分化した後は実払いの細胞当たり維持費が `0.585` 未満へ低下し、**価格構造（能力別価格差）と実払総コスト水準の効果は部分的に交絡**する（全条件で実払維持費を明示報告する）。(c) 強 RFT 遊泳や OEE の証拠とはしない。

### コア契約（`simulation\shared_lifecycle.py`・opt-in・後方互換）

- **変更範囲:** コア変更は `simulation\shared_lifecycle.py` のみ（`ResourceGrid`, `experiments\shared_lifecycle\ecology.py`, `experiments\shared_lifecycle\interpreter_ecology_evolution.py` は無変更）。`SharedLifecycleWorld.snapshot()` は一切変更せず、既定 `EnergyCostConfig(capability_cost=None)` は Step 3-C ゴールデン SHA-256 ダイジェスト（`tests\test_interpreter_ecology.py`）および既存の `profile_maintenance_costs` 検証契約（`tests\test_bending_ecology.py`）とビット単位一致を維持する。
- **`CapabilityCostConfig`（frozen dataclass）:** `base_maintenance=0.12`, `reproduce_maintenance=0.35`, `bud_maintenance=0.05`, `actuation_maintenance_rate=0.10`（全項目を非負有限実数で厳格検証）。`maintenance_for(preset: BendingTissuePreset, *, can_reproduce: bool, axial_only: bool = False) -> float` は、`preset.can_contract` 時に `actuation = max_strain + (0.0 if axial_only else max_bend_angle)`（非収縮時は `0.0`）を用い、次式で 1 区間当たり維持コストを算出する。
  - 既定重み `(0.12, 0.35, 0.05, 0.10)` での厳密値: `P0 (stem) = 0.585`（`axial_only: 0.535`）、`P1 (muscle) = 0.250`（`0.155`）、`P2 (skeleton) = 0.170`（`0.170`）、`Homogeneous = 0.605`（`0.540`）。
- **`EnergyCostConfig` 排他検証と `SharedLifecycleWorld.maintenance_cost_for_cell()`:**
  - `EnergyCostConfig.capability_cost: CapabilityCostConfig | None = None` を追加。`capability_cost` 設定時は `profile_maintenance_costs is not None` および `maintenance_cost != 0.0` を明示 `ValueError` で拒否し、`EnergyCostConfig.maintenance_cost_for(profile)` 直接呼び出しも `ValueError` とする。
  - `SharedLifecycleWorld.__init__` は `tissue_bending=False` かつ `cost_config.capability_cost is not None` を `ValueError` で拒否する。
  - `SharedLifecycleWorld.maintenance_cost_for_cell(cell)` が `can_reproduce = "reproduce" in cell.interpreter.profiles[cell.profile].slot_defs` と `self.preset_for(cell)`・`self.axial_only` から維持費を算出し、`_reserve_spawn` および `_apply_metabolism` の**全 2 箇所**を置換した。

### スライス 2 実験契約（`experiments\shared_lifecycle\capability_cost_evolution.py`）

- **始祖・環境・物理・変異:** 始祖は `minimal_hinged_bending_founder_genome()`（`22 -> 15`）。単一資源 `9×9` アリーナ（`cell_size=1.2, capacity=5.0, regen_per_interval=0.40, max_intake_per_cell=1.5, initial_fill=1.0, diffusion_rate=0.05`；土壌肥沃度なし・副産物なし）。純線形 RFT 物理（`dt=0.005, drag=0.20, bond_normal_drag=6.0, quadratic_drag=0.0, spring_stiffness=10.0, repulsion_stiffness=200.0, max_strain=0.20, max_overlap=0.45, max_bond_ratio=2.2, max_speed=15.0, max_cells=128`；`repulsion_stiffness`/`max_overlap` は下記 Stage-0 パイロット事前較正により確定）。コスト・ライフサイクルは `contraction_cost_rate=0.10, bend_cost_rate=0.10, bud_cost=1.0, reproduce_cost=2.0, reproduce_min_energy=4.0, E0=5.5, Emax=8.5, bond_energy_transfer_rate=0.25`, `DeathConfig(True, max_age=80, corpse_return_fraction=0.0)`, `SeparationConfig(1.5, 0.8)`。変異は `MutationConfig(0.2, 0.2, 0.05, 0.1, 0.1)`, `StructuralMutationConfig(0.10, 0.10, max_hidden=12, max_connections=36, add_weight_range=1.0)`。
- **4 条件 × 6 seed (`0..5`) × 2,000 区間（`timeout_seconds=300.0`、`tissue_bending=True, environment_sensing=True, bond_signaling=False, axial_only=False, profile_one_reproduce_enabled=False, save_final_genomes=True, compact_events=True, verify_replay=True` を全条件明示指定）:**
  1. `capability_coevolution`: `CapabilityCostConfig(0.12, 0.35, 0.05, 0.10)`, `homogeneous_tissue=False`, `interpreter_slot_mutation_prob=0.005`
  2. `uniform_coevolution`: 均一 `maintenance_cost=0.585`, `homogeneous_tissue=False`, `interpreter_slot_mutation_prob=0.005`
  3. `capability_homogeneous`: `CapabilityCostConfig(...)`, `homogeneous_tissue=True`（全細胞 `0.605`）, `interpreter_slot_mutation_prob=0.005`
  4. `capability_fixed_interpreter`: `CapabilityCostConfig(...)`, `homogeneous_tissue=False`, `interpreter_slot_mutation_prob=0.0`
- **二重単離再発生アッセイ・5 区分ボディプラン・維持費会計検証:**
  - **独立単一ソース腕ビルダーと分離キャッシュ鍵（`--assay-workers 6`, Windows Job Object 収容、親プロセス再計算ゼロを単体テスト検証）:** Tank A（無給餌 `E0=Emax=28.0`, RFT＋等方＋既定配線リセット、`assay_steps=120, assay_min_post_dev_steps=50, assay_max_cells=32`）は鍵 `(genome_hash, interpreter_hash, homogeneous_tissue, axial_only)`、Tank B（**条件別生態一致コスト** `replace(condition_cost, reproduce_min_energy=1e9)`、均一 `95×95` 給餌格子［端上限 `< 55.8`］、`E0=5.5, Emax=8.5, bond_energy_transfer_rate=0.25, max_age=None`）は鍵 `(genome_hash, interpreter_hash, homogeneous_tissue, axial_only, cost_config_hash)` で管理。
  - **排他網羅 5 区分 `classify_body_plan`:** `all_stem`（`P0>0, P1=0, P2=0`）、`stem_plus_muscle`（`P0>0, P1>0, P2=0`）、`stem_plus_skeleton`（`P0>0, P1=0, P2>0`）、`three_tissue`（`P0>0, P1>0, P2>0`）、`stemless`（`P0=0, P1+P2>0`）。In-situ 最終生存全 Agent（`final_snapshot.json`）および Tank B 生存腕に適用し、非生存 Tank B 腕は `unclassified_by_status` へ計上して総数一致を検証する。
  - **毎区間・累計維持費会計検証（`verify_maintenance_accounting`）:** `metrics.csv` の前区間 Profile 細胞数（`t=0` は `{0:1, 1:0, 2:0}`）から算出した理論請求額 `due_t` が毎区間 `-1e-9 <= due_t - maintenance_paid_t <= c_max * cell_deaths_t + 1e-9` を満たし、かつ累計 $\sum_t \text{due}_t$ が `final_snapshot["cumulative_balance"]["maintenance_due"]` と `<= 1e-9` で一致することを全ランに課す。
  - **アッセイ失敗ポリシー（承認済み）:** `unexpected_reproduce > 0`・`assay_timeout_failures > 0`・非絶滅条件の `evaluated_pairs == 0`・Tank A 等方解析残差 `> 1e-9`・Tank B 端接触（`max_abs_coord >= 55.8`）はいずれも `acceptance.passed` を厳格不合格とする。単離タンク腕内の稀な非タイムアウト `PhysicsFailure` は理由別に明示集計し `ok` 統計から除外した上で透明報告する（全 seed 絶滅条件は `analytical_drift_status = "no_survivors"` として明示記録）。

### Stage-0 3 条件パイロット事前較正と本番 24 本実行結果（`outputs\capability_cost_slice2_v1`）

- **Stage-0 事前較正の経緯（保全済み）:**
  1. **初回パイロット（`outputs\capability_cost_slice2_pilot_s0`, `repulsion_stiffness=100.0, max_overlap=0.35`, 3 条件 seed 0）:** `capability_coevolution`（`54.63s / replay 48.67s`, `46` cells [`27/7/12`], 実払維持費 `0.473`, Tank B 分化 `44.8%`）と `capability_homogeneous`（`38.04s / replay 42.82s`, `45` cells 全 P0）は全ゲートを通過した一方、`uniform_coevolution` seed 0 が区間 `1400/2000` で決定論的 `PhysicsFailure: overlap_limit`（独立リプレイ一致）により停止し、`pilot_gate.passed=False` で中断した。原因調査の結果、数値刻み誤差でも P2 硬骨格衝突でもなく、外部非接触（最寄り外部細胞 `1.43 > 1.0`）の同 Agent 内結合ペア `cell-001659`（P0 幹）–`cell-001677`（P1 筋）が、区間 `1399` での高速後方出芽（`v=[+2.253, +0.459]`）＋新ヒンジ曲げ／能動収縮により相対速度 `~2.7` で衝突し、軟球最大停止エネルギー $\frac{1}{2}\cdot 100\cdot 0.35^2 = 6.125$ を連続力学的に超過（`overlap=0.351863 > 0.35`）したためと特定した。
  2. **承認済み事前較正（案 1）と再パイロット（`outputs\capability_cost_slice2_pilot_s0_rep200`, `repulsion_stiffness=200.0, max_overlap=0.45`）:** 停止エネルギー上限を $\frac{1}{2}\cdot 200\cdot 0.45^2 = 20.25$（$\sqrt{200}\cdot 0.005 \approx 0.071 \ll 1$）へ引き上げた再パイロットで **3/3 全完走・物理失敗 0・`pilot_gate.passed=True`・`acceptance.passed=True`**（本試行 `28.1–44.7s`・リプレイ `30.4–50.6s`・6 ワーカー解析 `43.83s`・単一腕最大 `1.11s`・24 本外挿総時間 `36.96 min <= 120 min`）を確認し、本番 24 本へ進んだ。
- **本番実行コマンドと技術的検証:**
  - `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.capability_cost_evolution --out-dir outputs\capability_cost_slice2_v1 --evolution-steps 2000 --timeout-seconds 300.0 --assay-workers 6`（本試行計 `784.2s`＋独立リプレイ計 `885.6s`＋6 ワーカー並列アッセイ `268.0s`［1,466 Tank A + 1,466 Tank B 腕、単一腕最大 `7.71s`］＝総実行時間 `32.61 分`、ディスク `374.6 MiB`）。
  - **全 24/24 ラン検証通過（`acceptance.passed=True`）:** `completed`・`2000/2000` 区間・`replay_exact_match=True`・`non_stem_agent_births == 0`・維持費会計検証全件通過・保存誤差最大 `resource=2.08e-10 / cell=1.78e-10`（全件 $\le 10^{-9}$）。全 24 本および全 2,932 アッセイ腕で **`PhysicsFailure = 0`・`timeout = 0`・`unexpected_reproduce = 0`**。全 4 条件で Tank A 等方 2D 解析解残差ゲート通過（計 `795` `ok` ペア、最大残差 `4.88e-15`）、Tank B 端非接触（最大 `32.60 < 55.8`）。`max_cells=128`・`max_hidden=12`・`max_connections=36` 到達率は全条件中央値 `0.0%`（`structural_attempts_blocked` は 23/24 本で `0`、最大 `2`）。

#### 条件別結果（per-seed 中央値［IQR］、`outputs\capability_cost_slice2_v1`, verified 24/24）

| 指標 | `capability_coevolution` (生存 5/6) | `uniform_coevolution` (生存 4/6) | `capability_homogeneous` (生存 6/6) | `capability_fixed_interpreter` (生存 5/6) |
|---|---|---|---|---|
| 生存数 / 早期絶滅 seed (区間) | 5/6 (s1: t=452) | 4/6 (s2: t=338, s3: t=623) | **6/6** (なし) | 5/6 (s0: t=348) |
| 実払維持費 / cell-interval (n=6) | **0.484** [0.035] | 0.581 [0.001] | 0.600 [0.000] | 0.513 [0.037] |
| 出生数 / `buds` (n=6) | 2,044.5 [217.5] / **705.0** [534.5] | 1,834.0 [1,546.5] / 392.5 [424.3] | 1,980.0 [339.5] / 499.5 [94.3] | **2,089.5** [506.5] / 455.0 [207.5] |
| 非幹細胞稼働区間数 (/2000, n=6) | **1,950.5** [151.8] | 1,390.0 [692.3] | 0.0 [0.0] | 1,595.0 [576.3] |
| 最終非幹細胞割合（生存 seed） | **0.190** [0.130] (5/5 > 0) | 0.072 [0.056] (3/4 > 0) | 0.000 [0.000] | 0.127 [0.451] (3/5 > 0, max 0.509) |
| 累計結合エネルギー輸送 (n=6) | **3,839.3** [2,691.2] | 904.7 [1,190.4] | 1,300.8 [179.9] | 2,454.7 [1,232.7] |
| In-situ 分化 Agent 率（生存 seed） | **0.171** [0.131] | 0.039 [0.048] | 0.000 [0.000] | 0.080 [0.182] |
| In-situ 5 区分合計 (`stem`/`+P1`/`+P2`/`3t`/`less`) | `182 / 12 / 5 / 1 / 8` (208) | `155 / 2 / 1 / 0 / 4` (162) | `262 / 0 / 0 / 0 / 0` (262) | `177 / 9 / 1 / 0 / 15` (202) |
| Tank B 分化 Agent 率（生存 seed） | **0.195** [0.072] | 0.046 [0.032] | 0.000 [0.000] | 0.080 [0.212] |
| Tank B 5 区分重み合計 (`stem`/`+P1`/`+P2`/`3t`/`less`) | `176 / 20 / 12 / 0 / 0` (208) | `153 / 6 / 2 / 1 / 0` (162) | `262 / 0 / 0 / 0 / 0` (262) | `175 / 19 / 8 / 0 / 0` (202) |
| Tank B `dev_cells` (`P0 / P1 / P2`) | 1.34 [0.65] (1.04 / **0.13** / 0.04) | 1.23 [0.43] (1.05 / 0.05 / 0.03) | 1.15 [0.80] (1.15 / 0 / 0) | **1.94** [0.35] (1.00 / 0.04 / **0.14**) |
| Tank B `Δdev_cells` / `Δnon_stem`（配線リセット） | -0.10 [0.37] / 0.00 [0.11] (max +1.43) | 0.00 [0.07] / 0.00 [0.03] | 0.00 [0.00] / 0.00 [0.00] | 0.00 / 0.00 |
| Rarefied Genomes / Interps (`k=10`) | 10.00 / 5.43 [0.52] | 10.00 / **6.26** [0.90] | 10.00 / 5.58 [0.60] | 10.00 / 1.00 [0.00] |
| 27 座位 Hamming (`within` / `between_plans`) | 2.76 [1.46] / 2.62 [1.98] | 2.01 [0.38] / 1.88 [0.64] | 2.95 [0.16] / N/A | 0.00 / 0.00 |
| Operable Env `{18..20}`（med.） / 動的 `bend` 率 | **0.341** / **0.927** | 0.250 / 0.592 | 0.000 / 0.107 | 0.029 / 0.000 |
| Tank A 生 `rft_disp` 中央値 / 最大（純 `rft-iso` 最大） | 0.0017 / 0.0403 (+0.0189) | 0.0000 / 0.0151 | 0.0000 / 0.1699 | 0.0004 / 0.0704 (**+0.0704**) |

- **観察（事実）:**
  - **能力連動コストによる自律生殖細胞–体細胞分化の増大と一貫性:** `capability_coevolution` は生存 5/5 全 seed で最終時点まで非幹細胞を維持し（稼働区間中央値 `1,950.5/2,000`、最終非幹割合中央値 `19.0%`、In-situ 分化率 `17.1%`、Tank B 分化率 `19.5%`［IQR `7.2%`］）、均一対照 `uniform_coevolution`（In-situ `3.9%`、Tank B `4.6%`［IQR `3.2%`］）の **`4.2` 倍**、`capability_homogeneous`（`0.0%`）との対比を明確に示した。実払維持費中央値は `capability_coevolution` `0.484`・`capability_fixed_interpreter` `0.513` へ低下したのに対し、`uniform_coevolution` は `0.581`、`capability_homogeneous` は `0.600` に留まった。
  - **体細胞→生殖細胞の結合エネルギー輸送の急増:** 累計結合エネルギー輸送は `capability_coevolution` が中央値 **`3,839.3`**（`uniform_coevolution` `904.7` の `4.2` 倍、`capability_homogeneous` `1,300.8` の `3.0` 倍、`capability_fixed_interpreter` `2,454.7`）に達し、低維持費の非幹細胞（`P2` 骨格・`P1` 筋肉）が周囲資源を吸収して `P0` 幹細胞へ輸送する分業体制（Tank B で最大 `{P0:1, P2:31}` の 32 細胞骨格採餌コロニーが `capability_coevolution/seed_2`・`capability_fixed_interpreter/seed_4,5` 等で複数発生）が確認された。
  - **`InterpreterGenome` 共進化の役割と個体レベル因果:** `capability_fixed_interpreter` も 3/5 生存 seed で強い非幹分化に到達した（seed 3: 最終 `P1=21`・Tank B 分化率 `45.7%`、seed 5: 最終 `P2=27`・Tank B `dev_cells=4.91`）一方、残り 2 seed（s1, s2）は `0.0%` へ退行して seed 間分散が極めて大きかった（Tank B 分化率 IQR `21.2%` vs `capability_coevolution` の `7.2%`）。Tank B 対照配線リセットでは計 **17 ペア**で `Δnon_stem_cells != 0` の直接因果が観測され、特に `capability_coevolution/seed_2` の 2 ペアでは進化配線（`P0.child_profile_logits`, `P2.bud` 再配線）が `{P0:1, P2:31}` を生成するのに対し既定配線へ戻すと `{P0:1, P2:2}` へ崩壊する **`Δnon_stem_cells = +29`**、また `seed_3` の 3 ペアでは全幹 `{P0:5..6}` から `{P0:1, P2:2}` への転換（`Δnon_stem=+2, Δdev_cells=-2..-3`）を確認した。一方、生存 Agent の約 `80%` は依然 `all_stem` であるため集団全体の中央値 `Δnon_stem` は `0.00` であり、`hamming_between_body_plans`（`2.62`）と `hamming_within_same_body_plan`（`2.75`）の乖離は生じなかった。
  - **推進と生存マージン:** Tank A `795` `ok` ペア中で強 RFT 遊泳（`>0.30`）は **0 件**（純 `rft - iso` 最大 `+0.0704`、`capability_fixed_interpreter/seed_1` の 4 細胞 2 ヒンジ全幹個体）。また 4/24 本で区間 `338–623` に早期絶滅が発生した（`capability_homogeneous` のみ 6/6 生存）。
- **解釈（観察との分離）と限界:**
  - **能力連動コストの有効性と交絡の明示:** 本結果は、Profile ID ハードコードなしに能力由来維持コストを課すだけで、スライス 1 では低迷していた非幹細胞分化と体細胞→生殖細胞エネルギー輸送が自律進化で再現性高く立ち上がることを示す。ただし、`uniform_coevolution` が始祖 `P0` 水準（`0.585`）に固定されているため、非幹分化によって実払維持費が `0.484–0.513` へ下がった効果（総コスト軽減）と純粋な相対価格差（能力別単価）の効果は本 4 条件では部分的に交絡している。
  - **重みの設計依存と将来方向:** `(0.12, 0.35, 0.05, 0.10)` および `max_strain + max_bend_angle` は設計者選定の一様物理重みであり、重み感度や有限細胞容量の連続配分シンプレックス表現（将来 TODO）は未検証である。また、現行の均一単一資源アリーナでは約 `80%` の個体が依然 `all_stem`（1 細胞または小型鎖）に留まり、`three_tissue`（P0+P1+P2 共存）は In-situ 1 件・Tank B 1 件と極めて稀である。より明確な 3 組織分業や複数生活史の共存を促すには、次段（スライス 3）で Field・物理反発力媒介の間接相互作用を導入する必要がある。
- **成果物と検証:**
  - 本番 `outputs\capability_cost_slice2_v1\`: `suite_manifest.json`、`suite_summary.json`、`developmental_assays.json`、`capability_cost_comparison.png`（4 パネル比較図・視覚確認済み）、`README.md`、全 24 ラン（`runs/<condition>/seed_<k>/`：`run_record.json`, `events_lifecycle.json`, `events_summary.json`, `metrics.csv/npz`, `lineage.json`, `final_snapshot.json`, `final_genomes.json`, `metadata.json`, `developmental_assay.json`）。
  - パイロット保全: 初回停止記録 `outputs\capability_cost_slice2_pilot_s0\` および事前較正後通過記録 `outputs\capability_cost_slice2_pilot_s0_rep200\`。
  - テスト: `tests\test_shared_lifecycle.py`（`CapabilityCostConfig` 入力検証・4 プリセット×`axial_only` 8 値厳密検証、`EnergyCostConfig` 排他検証・`tissue_bending=False` 拒否、`[P0, P1, P2]`／均質／`axial_only` の細胞別エネルギー減少厳密検証、`_reserve_spawn` 境界検証）、`tests\test_capability_cost_evolution.py`（既定設定・`to_dict/from_dict`、5 区分 `classify_body_plan` と絶滅 Tank B 腕集計、Tank B 生殖ゼロ・均質対照・コストハッシュ分離、`verify_maintenance_accounting` 実ロールアウト通過および改ざん 3 種拒否、アッセイ失敗ポリシー 6 境界、4 条件×2 seed×40 区間スモーク・`--analyze-only`・`assay_workers=1` vs `2` 完全一致＋親プロセス再計算ゼロ検証・タイムアウト失敗・3 条件パイロットゲート検証）。最終全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **900 passed, 1 skipped**（回帰なし）。

## 戦略 D 生態系トラック スライス 3（案 3B-i）: 受動代謝排泄プルーム化学場嗅覚（`byproduct_sensing=True`, 25 入力）

**状態:** 承認済み・完了（`outputs\chemical_plume_slice3_v1`, Part A 通過＋Part B `18/18` 全本検証通過・`acceptance.passed=True`；二層ハイブリッド戦略［戦略 D］生態系トラック第 3 スライス完了）  
**問い:** [`ProjectGrandDesign.md`](ProjectGrandDesign.md#相互作用知覚profile-コストのボトムアップ原則承認済み) のボトムアップ原則（対象 ID や捕食プリミティブを与えない局所物理場のみ）に従い、既存 `ByproductConfig` の受動代謝排泄物（Resource B、採取毒性ペナルティなし、Type 0 のみで `intake_b == 0.0`）を 25 入力目の化学場嗅覚（`inputs[22:25]` = 局所濃度・`grad_x`・`grad_y`）として opt-in 開放したとき、(1) Part A の手作り機構個体でプルーム回避による混雑緩和・採餌増が機能するか、(2) Part B の 2,000 区間自律進化下で化学場嗅覚配線が獲得・機能し、`InterpreterGenome` 共進化とどう相互作用するか。  
**証拠レベルと因果主張の境界:** Part A（手作り個体 3 腕 × 500 区間）は**機構証明**であり進化獲得の証拠ではない。Part B（3 条件 × 6 seed × 2,000 区間 = 18 本＋全本独立リプレイ完全一致）は**自律進化比較**である。Stage-2 因果遮断の 3 摂動（`baseline` / `lower_stock` / `higher_energy`）は**決定論的な初期条件頑健性摂動であり、独立乱数 seed の反復ではない**。本実験は 2 物質クロスフィーディング（Type 1 代謝なし）や OEE の証拠とはしない。

### コア・ランナー・監査契約（opt-in・後方互換・ゴールデン完全一致）

- **25 入力専用レイアウト（29 入力併用なし・`simulation\shared_lifecycle.py`）:**
  - `BYPRODUCT_SENSING_INPUT_IDS = (22, 23, 24)`、`BYPRODUCT_INPUT_SIZE = 25`、`SUPPORTED_INPUT_SIZES = (18, 22, 25, 26)`。`_expected_input_size(environment_sensing, bond_signaling, byproduct_sensing=False)` は `bond_signaling and byproduct_sensing` を `ValueError` で明示拒否し、`LifecycleAgent.__init__` は既存エラー文字列部分一致 `"18, 22, or 26 inputs and {expected_outputs} outputs"` を維持する。
  - `SharedLifecycleWorld.__init__` に opt-in `byproduct_sensing: bool = False`・`zero_byproduct_inputs: bool = False` を追加。厳格 `bool` 検証、`zero_byproduct_inputs=True` 単体拒否、`byproduct_sensing=True` 時の `environment_sensing=True`・`not bond_signaling`・`resource_config.byproduct is not None` を必須とし、Type 1 代謝（`initial_metabolism_type == 1`, `second_metabolism_type == 1`, `metabolism_mutation_prob > 0.0`）との併用を `ValueError` で拒否する。
  - **直交遮断契約:** `zero_environment_inputs=True` は `{18..21}` のみ、`zero_byproduct_inputs=True` は `{22..24}` のみをゼロ化する。
- **`ResourceGrid.sense_local(..., boundary="zero" | "reflect")` の境界区分（重要）:**
  - **Resource A（`{18..20}`, `metabolism_type=0`）は既定 `boundary="zero"` を維持:** グリッド外では `harvest() == 0` であるため、グリッド外隣接タイルを `0.0` とみなす従来挙動をビット単位で不変に保つ（端タイルで内向き資源勾配が生じる）。
  - **Byproduct B 嗅覚（`{22..24}`, `metabolism_type=1`）は `boundary="reflect"` を使用:** `SharedLifecycleWorld.inputs_for()` は `byproduct_sensing=True` 時に `sense_local(cell.position, metabolism_type=1, boundary="reflect")` を呼ぶ。グリッド外隣接タイルに局所タイルの正規化濃度 `local` を再利用するため、`_diffuse_pool()` の反射 Neumann 無流束境界と整合し、均一化学場では端タイル・隅タイルでも人工的な境界勾配 `(0.0, 0.0)` が生じない。
- **後方互換・ランナー・配線監査の一般化:**
  - `byproduct_sensing=False` 時、`SharedLifecycleWorld.snapshot()` および `experiments\shared_lifecycle\ecology.py` の `metadata.json` / `summary` は新規キーを一切追加せず、Step 3-C ゴールデン SHA-256 ダイジェスト（`tests\test_interpreter_ecology.py`）と完全一致を維持する。`byproduct_sensing=True` 時のみ `byproduct_sensing`, `zero_byproduct_inputs`, `final_byproduct_edge_agents`, `final_mean_byproduct_edges`, `total_byproduct_edge_births` を記録する。
  - `experiments\shared_lifecycle\interpreter_ecology_evolution.py`: `audit_interpreted_wiring` を `input_size = int(genome_dict["input_size"])` から `all_input_ids = range(0, input_size)`・`dynamic_input_ids = range(2, input_size)` を導出するよう一般化し、`_run_single_isolated_tank_interp` へ `byproduct_sensing` / `zero_byproduct_inputs` を透過接続した。
  - `experiments\shared_lifecycle\multiniche_longrun_evolution.py`: `audit_operable_sensing_and_wiring` を `input_size` 導出へ一般化し、`input_size == 25` 時のみ `direct_byproduct_sensing_reach`, `state_mediated_byproduct_sensing_reach`, `active_byproduct_sensing_reach`, `byproduct_direct_slots`, `byproduct_mediated_slots` を追記する（22 入力時は出力辞書無変更で、`state[0..2]` 出力ノード `22..24` を決して誤計上しない）。

### スライス 3 実験契約（`experiments\shared_lifecycle\chemical_plume_evolution.py`）

- **設定単一ソース（`ChemicalPlumeEvolutionConfig(CapabilityCostEvolutionConfig)`）:** スライス 2 検証済み既定（`CapabilityCostConfig(0.12, 0.35, 0.05, 0.10)`, `dt=0.005`, `repulsion_stiffness=200.0`, `max_overlap=0.45`, `max_cells=128`, `max_hidden=12`, `max_connections=36`, `9×9`, `cell_size=1.2`, `capacity=5.0`, `regen=0.40`, `E0=5.5`, `Emax=8.5`, `bond_energy_transfer_rate=0.25`, `max_age=80`, `evolution_steps=2000`, `seeds=(0..5)`, `assay_min_post_dev_steps=50`, `assay_reproduce_min_energy=1e9`, `assay_tank_b_grid_size=95`, `assay_tank_b_max_age=None`）を継承し、化学場 `ByproductConfig(capacity=3.0, initial_fill=0.0, excretion_fraction=0.50, diffusion_rate=0.15, decay_rate=0.10)`（採取毒性ペナルティなし）を追加。
- **始祖（`25 -> 15`, `output_ids = 25..39`）:** `minimal_hinged_bending_founder_25in()`（`minimal_hinged_bending_founder_genome()` のノード ID `>= 22` を `+3` シフト、無変異軌道の 22 入力始祖との完全一致を単体テスト検証済み）および Part A 用 `handbuilt_plume_avoiding_genome()`（`node 38 [profile_logit[2]]` バイアス `1.0`＋`ConnectionGene(23, 34, -6.0)`・`ConnectionGene(24, 35, -6.0)`）。
- **Part A（手作り機構証明・500 区間・`verify_replay=True`）:** `part_a_plume_on`（`zero_bp=False, exc=0.50`）、`part_a_plume_ablated`（`zero_bp=True, exc=0.50`）、`part_a_no_excretion`（`zero_bp=False, exc=0.0`：フラグ整合性パリティ対照）。読み取り専用の計測パスで `world.step()` 直前の実 `reflect` 勾配を **`reserved` `agent_birth` 試行**（`birth_overlap` 選別バイアスを回避）へ対合し、内点・端点別の `offset · chem_grad` と `ablated == no_excretion` 厳密一致（`events`, `agent_lineage`, `cells`, `bonds`, 非副産物 `balance_history`）を検証する。
- **Part B（自律進化・3 条件 × 6 seed × 2,000 区間 = 18 本、`--assay-workers 6`）:** 全条件で `use_capability_cost=True, homogeneous_tissue=False, axial_only=False, byproduct_sensing=True, verify_replay=True, compact_events=True, save_final_genomes=True`。
  1. `olfaction_coevolution`（`zero_byproduct_inputs=False`, `interpreter_slot_mutation_prob=0.005`）
  2. `olfaction_ablated_control`（`zero_byproduct_inputs=True`, `interpreter_slot_mutation_prob=0.005`）
  3. `olfaction_fixed_interpreter`（`zero_byproduct_inputs=False`, `interpreter_slot_mutation_prob=0.0`）
- **条件一致 Tank A / Tank B と Stage-2 多摂動因果遮断:**
  - Tank A（鍵 `(genome_hash, interpreter_hash, homo, axial, zero_bp)`）と Tank B（鍵 `(..., cost_config_hash, byproduct_config_hash)`）はいずれも `zero_byproduct_inputs=condition.zero_byproduct_inputs` を一致させて実行する。
  - Stage-2 は生存した `olfaction_coevolution` と `olfaction_fixed_interpreter` ランのみを対象に、稼働 `{22..24}` 到達（直接または状態媒介）を持つ `(genome, interpreter)` 代表を最大 2 系統（`top_abundant`, `max_byproduct_edges`）決定論的に選出し、無変異・`interpreter_genome` 原文渡しで 3 初期条件摂動（`baseline(1.0, 5.5)`, `lower_stock(0.8, 5.5)`, `higher_energy(1.0, 7.0)`）の ON/OFF（500 区間）を実行する。`agent_birth`/`cell_death` と最終細胞座標から算出する軌道ハッシュで独立軌道数を数え、`cumulative_intake` の平均差 $\Delta \ge 50.0$・相対差 $\ge 10\%$・独立軌道 $\ge 2$ で `adaptive_olfaction`（逆符号で `deleterious_olfaction`、その他 `neutral_hitchhiking`、辺なし `no_active_olfaction_edges`、未完了 `assay_failed`）へ 5 分類する。

### Stage-0 パイロットゲートと本番 18 本実行結果（`outputs\chemical_plume_slice3_v1`）

- **Stage-0 パイロット（`outputs\chemical_plume_slice3_pilot_s0`, `--pilot --assay-workers 6`）:** Part A 通過（`51.07s`）＋Part B 2 条件 seed 0 完走（`38.27s / replay 37.07s`, `35.81s / replay 39.29s`、保存誤差最大 `1.03e-10 <= 5e-10`）＋6 ワーカー解析 `67.15s`（Stage-2 12 腕実測 `22.54s`、単一アッセイ腕最大 `5.18s <= 15s`、単一 Stage-2 腕最大 `11.50s <= 60s`、18 本外挿解析 `10.54 min <= 20 min`、総時間 `33.96 min <= 120 min`）で **`pilot_gate.passed=True`・`acceptance.passed=True`** を初回で全通過した。
- **本番実行コマンドと技術的検証:**
  - `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.chemical_plume_evolution --out-dir outputs\chemical_plume_slice3_v1 --evolution-steps 2000 --timeout-seconds 300.0 --assay-workers 6`（Part A `33.4s`＋Part B 本試行計 `829.9s`＋独立リプレイ計 `853.2s`＋6 ワーカー解析 `441.8s`［Tank A 1,185 腕 + Tank B 1,185 腕、単一腕最大 `4.41s`＋Stage-2 78 腕 `160.2s`、単一腕最大 `21.55s`］＝総実行時間約 `36.0 分`、ディスク `483.7 MiB`）。
  - **全検証通過（`acceptance.passed=True`, Part A 通過＋Part B `18/18` 検証通過）:** 全 18 本 `completed`・`2000/2000` 区間・`replay_exact_match=True`・`non_stem_agent_births == 0`・`cumulative_intake_b == 0.0`・維持費会計検証全件通過・保存誤差最大 `resource=2.48e-10 / cell=2.64e-10`（全件 $\le 10^{-9}$）。Part B 全 18 本・Tank B 1,185 腕・Stage-2 78 腕で **`PhysicsFailure = 0`・`timeout = 0`・`unexpected_reproduce = 0`**（Tank A のみ `olfaction_ablated_control` で非タイムアウト `bond_limit` が 1 腕発生し透明記録）。全 3 条件で Tank A 等方 2D 解析解残差ゲート通過（計 `662` `ok` ペア、最大残差 `4.25e-15`）、Tank B 端非接触（最大 `42.16 < 55.8`）、`max_cells` / `max_hidden` / `max_connections` 到達率は全条件中央値 `0.0%`。

#### Part A 機構証明結果（`outputs\chemical_plume_slice3_v1\part_a`, 500 区間, `passed=True`）

| 腕 | 最終細胞 / Agent | 累計採餌 | 出生数 (`reserved` / `birth_overlap` 率) | 内点 `offset · chem_grad` (`n`) | 端点 `offset · chem_grad` (`n`) | 最終占有タイル / Agent NN 距離 |
|---|---:|---:|---:|---:|---:|---:|
| `part_a_plume_on` (`exc=0.50`) | **62 / 31** | **9,396.29** | **285** (`6529` / `0.682`) | **-0.01685** (`4297`) | **-0.01588** (`1982`) | **51** / **1.430** |
| `part_a_plume_ablated` (`zero_bp=True`) | 0 / 0 (`t=202` 絶滅) | 876.79 | 70 (`493` / `0.667`) | +0.02042 (`329`) | +0.03169 (`152`) | 0 / N/A |
| `part_a_no_excretion` (`exc=0.0`, パリティ対照) | 0 / 0 (`t=202` 絶滅) | 876.79 | 70 (`493` / `0.667`) | 0.00000 (`329`) | 0.00000 (`152`) | 0 / N/A |

- **フラグ整合性パリティ検証:** `part_a_plume_ablated == part_a_no_excretion` で `events`・`agent_lineage`・`cells`・`bonds`・非副産物 `balance_history` の 5 項目すべて完全一致（`passed=True`）。

#### Part B 条件別結果（per-seed 中央値［IQR］、`outputs\chemical_plume_slice3_v1`, verified 18/18）

| 指標 | `olfaction_coevolution` (生存 6/6) | `olfaction_ablated_control` (生存 5/6) | `olfaction_fixed_interpreter` (生存 6/6) |
|---|---|---|---|
| 生存数 / 絶滅 seed (区間) | **6/6** (なし) | 5/6 (s5: `t=1447`) | **6/6** (なし) |
| 累計採餌 `cumulative_intake` (n=6) | 53,954.9 [3,331.3] | 51,308.6 [8,429.6] | **55,826.5** [7,216.7] |
| 出生数 `agent_births` (n=6) | **1,883.0** [221.5] | 1,631.5 [685.5] | 1,726.5 [728.8] |
| `birth_overlap` 拒否率 (n=6) | 0.510 [0.040] | 0.507 [0.046] | 0.528 [0.087] |
| 最終空間分散（Agent NN 距離 / 占有タイル） | 1.307 [0.073] / 45.0 [2.2] | 1.252 [0.234] (n=5) / 45.0 [5.2] | **1.312** [0.060] / 45.0 [4.2] |
| `{22..24}` 辺保有 Agent 数 / 累計辺誕生数 | 1.0 [0.75] / 13.0 [2.0] | 0.5 [1.75] / 13.5 [5.25] | **7.0** [31.25] (s1:37, s4:48, s5:14) / 13.5 [3.25] |
| Operable `{22..24}` 到達（直接 / 状態媒介, full） | 0.025 [0.015] / 0.025 [0.015] | 0.000 [0.000] / 0.000 [0.026] | 0.021 [0.430] / **0.280** [0.817] |
| Operable `{22..24}` 到達（状態媒介, Tank B 観測） | 0.012 [0.025] | 0.000 [0.000] | **0.280** [0.817] |
| 実払維持費 / cell-interval (n=6) | 0.482 [0.032] | 0.490 [0.064] | 0.487 [0.113] |
| Tank B 分化 Agent 率（生存 seed） | 0.101 [0.068] | 0.065 [0.142] (n=5) | **0.218** [0.461] |
| Tank B `dev_cells` (`P0 / P1 / P2`) | 2.14 (1.50 / 0.01 / 0.75) | 1.46 (1.00 / 0.09 / 0.21) | 1.91 (1.00 / 0.08 / 0.53) |
| Rarefied Genomes / Interps (`k=10`) | 10.00 / 5.70 [0.61] | 10.00 / 6.20 [1.97] | 10.00 / 1.00 [0.00] |

#### Stage-2 多摂動因果遮断内訳（`olfaction_coevolution` vs `olfaction_fixed_interpreter`, `ablated_control` は対象外）

| 条件 | `adaptive_olfaction` | `neutral_hitchhiking` | `deleterious_olfaction` | `no_active_olfaction_edges` (seed) | `assay_failed` |
|---|---:|---:|---:|---:|---:|
| `olfaction_coevolution` | **1** (`s1/rep_0`) | 6 | 0 | 1 (`[3]`) | 0 |
| `olfaction_fixed_interpreter` | 0 | 6 | 0 | 3 (`[0, 2, 3]`) | 0 |

- **観察（事実）:**
  - **Part A の明確な機構実証:** 手作り個体 `handbuilt_plume_avoiding_genome()` は `part_a_plume_on` で 500 区間生存・採餌 `9,396.3`（対照 `876.8` の **`10.7` 倍**）・出生 `285`（対照 `70` の **`4.1` 倍**）・51 タイル分散を達成した一方、遮断対照と無排泄対照はビット単位で完全一致し区間 `202` で局所枯渇により絶滅した。`reflect` 境界下での事前勾配整合は内点（`-0.01685` vs `+0.02042`）だけでなく端点（`-0.01588` vs `+0.03169`）でも明確な負（勾配降下方向）を示した。
  - **Part B 集団レベル比較（n=6）:** `olfaction_coevolution` は 6/6 全 seed 生存（`olfaction_ablated_control` は 5/6、seed 5 が `t=1447` で絶滅）、採餌中央値 `53,954.9 vs 51,308.6`、出生数 `1,883.0 vs 1,631.5`、Agent NN 距離 `1.307 vs 1.252`、Tank B 分化率 `10.1% vs 6.5%` と上回った一方、IQR は大きく重なり、`birth_overlap` 拒否率（`51.0% vs 50.7%`）と占有タイル数（`45.0 vs 45.0`）には明確な差がなかった。`olfaction_fixed_interpreter` では seed 1（`37/41 = 90.2%`）・seed 4（`48/48 = 100%`）・seed 5（`14/25 = 56.0%`）の 3 seed で `{22..24}` 稼働到達を持つ系統が集団の大半へ広がった一方、残り 3 seed は `0%` だった。
  - **Stage-2 因果遮断の個別精査:** 事前登録基準を満たした `adaptive_olfaction` は `olfaction_coevolution/seed_1/rep_0` の **1 系統**（`mean_on=996.1 vs mean_off=701.4`, `Δ=+294.7`, `rel=+42.0%`, 3/3 独立軌道で `ON > OFF`；配線は局所濃度 `input 22 -> node 35 [reproduce_dy]` `w=+0.347` の単辺）。ただし同系統は `surviving_count=1` の少数系統で、単離 500 区間では ON/OFF とも最終的に絶滅しており（`baseline`/`lower_stock` とも `563.9 vs 506.4`・出生 `14 vs 8`、`higher_energy` で `1860.5 vs 1091.4`・出生 `44 vs 20`）、2D 勾配走化性（`{23, 24}` 両辺）ではない。一方、`olfaction_fixed_interpreter/seed_5/rep_1`（`input 22 -> node 31 [bud_dy]` `w=+1.193`）は 3/3 独立摂動すべてで `ON > OFF`（`Δ=+184.0`, 占有タイル `+2〜+11`, 全摂動 500 区間生存）を示したが、相対差 `+1.2% < 10%` のため事前基準どおり `neutral_hitchhiking` と分類された。`deleterious_olfaction` および `assay_failed` は全条件で `0` 件だった。
- **解釈（観察との分離）と限界:**
  - **機構の有効性と 2,000 区間自律獲得の障壁の分離:** Part A は、毒性ペナルティや個体 ID を一切与えなくても、受動代謝排泄プルームと反射無流束境界センサーだけで混雑回避・資源開拓が成立する十分な物理情報量を持つことを示した。しかし Part B の 2,000 区間では、無変異始祖の 2D 振動子（`state[0..1] -> reproduce_dx/dy`）だけで既に `~45` タイルへ拡散・生存できるため選択圧が穏やかであり、さらに 2D 勾配回避を新規獲得するには `{23 -> reproduce_dx < 0}` と `{24 -> reproduce_dy < 0}` の 2 本の適切符号辺が `3/25` の入力比率（ラン当たり `{22..24}` 辺誕生中央値 `13` 回）の中で同時に揃う必要がある。その結果、単辺の局所濃度利用（`input 22`）や中立ヒッチハイク普及は観察されたものの、2,000 区間で `olfaction_coevolution` が `olfaction_ablated_control` に対して集団レベルの強い走化性優位を確立する段階には至らなかった。
  - **今後の示唆:** 化学場嗅覚の自律進化をさらに引き出すには、(a) 空間パッチ・枯渇圧をより強くして非嗅覚振動子だけでは生存・拡散しにくい環境条件にする、(b) 細胞膜物理反発力など別モダリティの局所物理知覚（スライス 4 候補）を独立診断する、(c) 補助トラック（孤立アリーナ）での探索能力拡張（NEAT 交配還流等）を検討する、という道筋が明確になった。
- **成果物と検証:**
  - 本番 `outputs\chemical_plume_slice3_v1\`: `suite_manifest.json`、`suite_summary.json`、`developmental_assays.json`、`stage2_ablations.json`、`chemical_plume_comparison.png`（4 パネル比較図・視覚確認済み）、`README.md`、`part_a/`（`part_a_summary.json`, `part_a_mechanism.png`［4 パネル図・視覚確認済み］, 3 腕ディレクトリ）、全 18 ラン（`runs/<condition>/seed_<k>/`）、全 78 Stage-2 遮断腕（`stage2_ablations/`）。
  - パイロット保全: `outputs\chemical_plume_slice3_pilot_s0\`（`pilot_gate.passed=True`）。
  - テスト: `tests\test_shared_lifecycle.py`（`4×3` 厳密センサー検証、均一場端/隅 `reflect` vs `zero`、不正組合せ全種拒否、直交遮断、`snapshot()` 後方互換、25 入力変異リプレイ）、`tests\test_interpreter_ecology.py`（25 入力配線監査、`ecology.py` キー互換・Step 3-C ゴールデン維持、`_run_single_isolated_tank_interp` 25 入力）、`tests\test_multiniche_longrun.py`（25 入力直接/状態媒介/非稼働 `P2.bend` 監査、22 入力非誤計上）、`tests\test_chemical_plume_evolution.py`（設定往復、`25in==22in` 始祖軌道一致、内点勾配＋Part A パリティ、Tank B 条件一致キャッシュ鍵、再マップ `P0.reproduce` Stage-2 監査・独立軌道ハッシュ・5 ラベル網羅、3 条件スモーク並列パリティ・`--analyze-only`・失敗モード・パイロットゲート数式）。最終全スイート `$env:MPLBACKEND='Agg'; python -m pytest -q` → **913 passed**（回帰ゼロ確認）。

## 戦略 D 生態系トラック スライス 4（改訂案 2）: 11×11 動的土壌モザイク×増幅変異スケール下での化学場嗅覚因果監査

**状態:** 承認済み・完了（`outputs\lowkick_olfaction_slice4_opt2_v1`, Part A 通過＋Part B `17/18` 検証通過・`acceptance.passed=False`；ユーザー決定［案 a］により `soil_zero_wired_on seed=4` の決定論的 `bond_limit` 失敗を隠蔽せず確定記録；二層ハイブリッド戦略［戦略 D］生態系トラック第 4 スライス完了）  
**問い:** スライス 3 で観察された 2D 化学場走化性（`{23, 24}` 勾配回避）の自律獲得ボトルネックに対し、動的土壌枯渇モザイク（`11×11`）・増幅重み変異スケール（`weight_std=0.4, add_weight_range=3.0`）・ゼロ重みシード済み勾配 4 辺（`zero_wired_founder_25in()`）の下で、(1) ゼロ重みシード始祖から機能的な 2D 負走化性が単一要因対照（`zero_byproduct_inputs=True`）を上回って自律獲得されるか、(2) 未配線始祖（11 辺）からの新規構造辺発見とどの程度異なるか。  
**証拠レベルと因果主張の境界:**
- `11×11` 動的土壌モザイク（`regen=0.55`）・`evo_max_age=100`・`SeparationConfig(1.5, 0.80)`・増幅重み変異スケール（`weight_std=0.4, bias_std=0.1, add_weight_range=3.0`）は全 3 条件共通の**固定背景レジーム**であり、スライス 3 に対する変異スケールや動的土壌の単独因果証明とは主張しない。
- **`soil_zero_wired_on` vs `soil_zero_wired_ablated`** のみが完全対応の単一要因嗅覚因果対照である。`soil_unwired_on` vs `soil_zero_wired_on` は構造辺発見比較であると同時に初期辺数も `11` vs `15` で異なり、対応遮断腕を持たないため記述的比較に限定する。
- Part A（手作り個体 3 腕 × 500 区間）は機構証明であり進化獲得の証拠ではない。Stage-2 の 3 摂動（`baseline` / `lower_stock` / `higher_energy`）は決定論的な初期条件頑健性摂動であり独立乱数 seed ではない。Tank A/B の既定インタープリタ比較は**対照インタープリタリセット（paired interpreter reset）**と呼称する。

### 初回 Stage-0 パイロット不合格と承認済み案 2 へのピボット経緯（意思決定記録）

- **初回案 A パイロット（`outputs\lowkick_olfaction_slice4_pilot_s0`, `speed=0.35`, `2,000` 区間, `stage2_steps=500`, 4 条件設計のうち seed 0 の 3 条件実行 → `pilot_gate.passed=False` で即時停止）:**
  - 低キック `speed=0.35`（`0.80` の約 44% へ減衰であり除去ではない）下の Part A（500 区間, `116.91s`）は `passed=True`（ON 採餌 `12,947.0` vs Ablated `662.8` = **19.5 倍**、出生 `257 vs 27`［Ablated は区間 `~118` で絶滅］、`interior_dot=-0.0122 vs +0.0184`、5 項目パリティ `True`）を示し、Part B 全 3 ランとも飽和ゼロ（`max_cells_cap_hit_rate=0.0000`, `cell_limit_rejections=0`, ピーク `34 / 38 / 108`）・保存誤差 $\le 7.42\times 10^{-11}$・`acceptance.passed=True` だった。
  - しかし以下の理由で Stage-0 パイロットゲート 9 項目が不合格となったため、本番 24 本を起動せず即時停止した:
    1. **低キック 2 条件の生態絶滅:** `lowkick_zero_wired` seed 0 が区間 `562`（`peak=34, births=110, intake=4,814.3, birth_overlap=69.5%, min_fertility=0.356`）、`lowkick_zero_wired_ablated` seed 0 が区間 `965`（`peak=38, births=222, intake=8,465.5, birth_overlap=73.0%`）でともに局所土壌枯渇＋混雑により絶滅（`analytical_drift=no_survivors`、`events_diverged=True` だが双方最終座標空配列のため `final_positions_diverged=False`）。
    2. **生存 `highkick_zero_wired`（`speed=0.80`）の実行時間超過:** `final_cells=75, agents=55, peak=108, births=2,183, intake=74,942.0` と非飽和で 2,000 区間完走した一方、本試行 `173.38s`・リプレイ `206.21s`（`> 150s`）、最大 Stage-2 腕 `64.49s`（`> 60s`, 平均 `35.04s`）、24 本外挿解析 `34.59 min`（`> 20 min`；外挿総時間 `45.17 min` は 2 ラン早期絶滅による過小見積りで、全 24 本生存時は ~190–200 分規模）と時間ゲートを超過した。
  - なお記述的所見（n=1）として、初回パイロットの `highkick_zero_wired` seed 0（2,000 区間）では Stage-2（`source kick_speed=0.80`）で `rep_0`（`de_novo 24->25`［`state[0]`］＋`seeded 24->35` 等 5 辺）が `adaptive_olfaction`（`mean_on=15,497.8 vs mean_off=3,538.9`, `Δ=+11,958.9 / +337.9%`, 3/3 摂動勝利, `lower_stock` OFF は絶滅）、`rep_1` が `deleterious_olfaction`（`-1,612.9 / -13.2%`）と判定された。
- **承認済みピボット（案 2）と不採用代替案:**
  - `speed=0.50〜0.55` への中途調整や時間ゲート緩和案は採らず、初回パイロットで非飽和生存と適応シグナルを確認した `11×11` 動的土壌＋`speed=0.80` レジームへ完全対応の単一要因遮断対照を置く **改訂案 2（3 条件 × 6 seed × `1,500` 区間 = `18` 本、Stage-2 `400` 区間・最大 `144` 腕、6 ワーカー）** をユーザー承認により採用した。
  - **シード 0 選択バイアス防止契約:** 初回パイロットで `speed=0.80` seed 0（2,000 区間）を既に観察しているため、`suite_summary.json`・`README.md`・本正本すべてで **全検証 seed (`0..5`)** に加え、厳密なサンプル外 **ホールドアウト 5 seed (`1..5`)** の集計と Stage-2 件数を併記する。
- **改訂案 2 再パイロット（`outputs\lowkick_olfaction_slice4_pilot_opt2_s0`, `--pilot --assay-workers 6` → `pilot_gate.passed=True`）:**
  - Part A（500 区間, `speed=0.80`, `56.22s`）通過（`15,666.1 vs 888.8` = 17.6 倍, 出生 `346 vs 56`, `interior_dot=-0.0118 vs +0.0214`, パリティ `True`）。
  - Part B seed 0 の 2 条件（`soil_zero_wired_on`: `52.30s / replay 52.23s, cells=83, peak=108, births=1,571`；`soil_zero_wired_ablated`: `40.55s / replay 38.30s, cells=76, peak=79, births=1,697`）が双方生存・イベント/最終座標分岐（`passed=True`）・飽和率 `0.0000`・保存誤差 $\le 5\times 10^{-10}$ で通過。
  - 6 ワーカー解析 `102.44s`（Stage-2 12 腕 `31.97s`、単一アッセイ腕最大 `4.64s <= 15s`、単一 Stage-2 腕最大 `15.01s <= 60s`、18 本外挿解析 `16.32 min <= 20 min`、総時間 `44.76 min <= 120 min`）により全ゲート通過（`reasons=[]`）。

### スライス 4（改訂案 2）実験・監査契約（`experiments\shared_lifecycle\lowkick_olfaction_evolution.py`, コア無変更）

- **コア・既存ハーネス無変更:** `simulation\` およびスライス 1〜3 の既存ハーネス・テストは一切変更していない（`tests\test_lowkick_olfaction_evolution.py` を新規追加し、既存 913 件＋新規 6 件＝計 **919 passed** を確認）。
- **設定単一ソース（`LowKickOlfactionConfig(ChemicalPlumeEvolutionConfig)`）:** `evo_width=11, evo_height=11, evo_regen_per_interval=0.55, evo_max_age=100, evolution_steps=1500, stage2_steps=400, part_a_steps=500, separation_config=SeparationConfig(1.5, 0.80)`, `SoilFertilityConfig(initial=1.0, baseline=1.0, min=0.35, max=2.0, corpse_gain=0.45, harvest_depletion=0.02, relaxation=0.01)`（Tank B は `soil_fertility=None` 継承）, `MutationConfig(weight_probability=0.2, bias_probability=0.2, activation_probability=0.05, weight_std=0.4, bias_std=0.1)`, `StructuralMutationConfig(split_prob=0.10, add_prob=0.10, max_hidden=12, max_connections=36, add_weight_range=3.0)`, `pilot_max_cells_cap_hit_rate=0.05`（その他能力コスト・排泄プルーム・物理 `dt=0.005, repulsion=200.0, max_overlap=0.45, max_cells=128` はスライス 3 継承）。
- **始祖と 3 条件（各 6 seed `0..5` × `1,500` 区間 = 18 本、`verify_replay=True`, `interpreter_slot_mutation_prob=0.005`）:**
  - `zero_wired_founder_25in()`: `minimal_hinged_bending_founder_25in()`（11 辺）に `_SEEDED_GRAD_EDGES = ((23, 30), (24, 31), (23, 34), (24, 35))`（`w=0.0`）を加えた 15 辺始祖（非ゼロ副産物入力発生下での 20 ステップ無変異軌道完全一致を単体テスト確認済み）。
  - 3 条件: `soil_zero_wired_on`（`zero_wired`, `zero_bp=False`）、`soil_zero_wired_ablated`（`zero_wired`, `zero_bp=True`）、`soil_unwired_on`（`unwired`, `zero_bp=False`）。
- **実効配線剪定・系統由来追跡・条件付き機能走化性プローブ・全段メタデータ検証:**
  - `strip_zero_weight_edges`: 無効辺・`|w| <= 1e-12` を除去し、さらに残余非ゼロ辺で `output_ids` へ到達不能なデッドエンド分岐（`w=0` シード辺の `split` が生む `23 -> h (w=1)` 等）を逆探索剪定する。配線監査と Stage-2 代表選出の双方に剪定済みコピーを渡し、Stage-2 実行時のみ `(genome_hash, interpreter_hash)` から未剪定原文へ戻す（`ecology.py` の生 `final_byproduct_edge_*` は獲得証拠に用いない）。
  - `audit_effective_byproduct_wiring`: 4 本のシード座標辺を 4 状態（`negative / positive / zero / absent`）で `bud` / `reproduce` 別に排他分類し、`lineage.json`＋`events_lifecycle.json` の `structural_mutation` 履歴から各実効 `{22..24}` 辺の由来（`seeded` 直結／`split` 連鎖 vs `de_novo` `add`［`split` 後の同座標再 `add` を含む］）を厳密追跡する。
  - `probe_functional_chemotaxis`（一次機能指標）: 固定 Profile 0 幹細胞入力（`dev=(0,0), rel=0, mask=0, res_local=0.5, res_g=(0,0), norm_energy=0.7, chem_local=0.45`）＋4 合成勾配 `(±0.2, 0), (0, ±0.2)` ごとに `state[0..3]` 循環ロールアウト（`burn_in=15 + measure=20`＝計 80 ステップ）を実行し、`reproduce` / `bud` の平均 $\hat{\mathbf{u}}(\mathbf{g})\cdot \hat{\mathbf{g}}$ を算出（`||u|| <= 1e-12` は `0.0` 定義・回数記録）。事前宣言正基準は `soil_zero_wired_on` の seed 中央値 `repro_alignment < -0.05` かつ生存ペア seed の `>= 4/6` で `soil_zero_wired_ablated` より厳密に負。
  - 全段 `metadata.json` 検証ゲート（Part A・Part B・Stage-2 の `separation_config`, `death_config`, `resource_config.soil_fertility`, `zero_byproduct_inputs`, `founder_kind`, `mutation_config`, `structural_mutation_config` を厳密照合し不一致ランを `verified_keys` から除外）と飽和報告（パイロットでは `max_cells_cap_hit_rate <= 0.05`［欠損・空系列は不合格］を硬停止ゲート、本番では `acceptance.passed` を落とさず全ラン `max_cells_cap_hit_rate`・`cell_limit` 拒否数を透明記録）。

### 本番 18 本実行結果（`outputs\lowkick_olfaction_slice4_opt2_v1`, `17/18` 検証通過・`acceptance.passed=False`）

- **実行コマンドと運用実績:**
  - `$env:MPLBACKEND='Agg'; python -m experiments.shared_lifecycle.lowkick_olfaction_evolution --out-dir outputs\lowkick_olfaction_slice4_opt2_v1 --assay-workers 6`（Part A `50.54s`＋Part B 本試行計 `748.1s`＋独立リプレイ計 `807.5s`＋6 ワーカー解析 `782.0s`［Tank A 1,800 腕＋Tank B 1,800 腕、単一腕最大 `5.63s`＋Stage-2 102 腕 `240.4s`、単一腕最大 `30.92s`］＝総実行時間約 `39.8 分`、ディスク `558.6 MiB`）。
- **技術的検証と `1/18` 決定論的物理失敗の透明記録:**
  - **`acceptance.passed=False`（`17/18` 検証通過・失敗 1 件）:** 唯一の不合格は **`soil_zero_wired_on seed=4`** で、区間 `1306/1500`（`t=130.65`）に `failure_reason='bond_limit'`（`bond_limit (after): cell-002142, cell-002147`, `max_bond_ratio=2.2`）で決定論的停止した（`replay_exact_match=True`, 保存誤差最大 `resource=9.53e-11 / cell=6.48e-12`, `final_cells=112, births=1,213`）。停止時点で `16` 細胞・`12` 細胞の大型多細胞個体（`67` P2 骨格細胞・`30` ヒンジ）へ発達しており、増幅変異スケール下で大型 P2 骨格体の結合伸長が `max_bond_ratio=2.2` を超過したものである。ユーザー決定（案 a）に基づき、閾値変更や再走での隠蔽は行わず `17/18`・`acceptance.passed=False` として確定記録した（孤立 Tank A アッセイでも非タイムアウト `bond_limit` が計 5 腕［`soil_zero_wired_ablated` 4 腕・`soil_zero_wired_on` 1 腕］発生し透明記録）。
  - **検証通過 17 本の整合性:** 全 17 本で `1500/1500` 完走・`replay_exact_match=True`・`non_stem_agent_births == 0`・`cumulative_intake_b == 0.0`・維持費会計検証全通過・全段 `metadata.json` 一致・保存誤差最大 `resource=1.605e-10 / cell=2.597e-10`（全件 $\le 10^{-9}$）。全条件でタイムアウト `0`・`unexpected_reproduce == 0`・Tank A 等方解析残差最大 `8.27e-15`（`778` `ok` ペア）・Tank B 端非接触（最大 `46.18 < 55.8`）。飽和率は **16/17 本で `0.0000`**（`cell_limit=0`）、`soil_zero_wired_on seed=5` のみ `0.0107`（`peak=128, cell_limit=735`）。

#### Part A 機構証明結果（`outputs\lowkick_olfaction_slice4_opt2_v1\part_a`, 500 区間, `speed=0.80`, `11×11` 土壌, `passed=True`）

| 腕 | 最終細胞 / Agent | 累計採餌 | 出生数 (`reserved` / `birth_overlap` 率) | 内点 `offset · chem_grad` (`n`) | 端点 `offset · chem_grad` (`n`) | 最終占有タイル / Agent NN 距離 |
|---|---:|---:|---:|---:|---:|---:|
| `part_a_plume_on` (`exc=0.50`) | **57 / 33** | **15,666.06** | **346** (`11881` / `0.705`) | **-0.01177** (`8618`) | **-0.01108** (`2685`) | **44** / **1.468** |
| `part_a_plume_ablated` (`zero_bp=True`) | 0 / 0 (`t=189` 絶滅) | 888.84 | 56 (`592` / `0.667`) | +0.02139 (`411`) | +0.04025 (`181`) | 0 / N/A |
| `part_a_no_excretion` (`exc=0.0`, パリティ対照) | 0 / 0 (`t=189` 絶滅) | 888.84 | 56 (`592` / `0.667`) | 0.00000 (`411`) | 0.00000 (`181`) | 0 / N/A |

- **フラグ整合性パリティ検証:** `part_a_plume_ablated == part_a_no_excretion` で 5 項目すべて完全一致（`passed=True`）。なお再利用した Part A 図表ヘッダおよび `purpose` はスライス 3 ラベルを保持しつつ、実測は本スライス 4 案 2 の `11×11` 動的土壌＋`speed=0.80`（`max_age=100`）で実行されている。

#### Part B 条件別結果 — 全検証 seed (`0..5`, `n=5/6/6`) とホールドアウト seed (`1..5`, `n=4/5/5`) 併記（per-seed 中央値［IQR］）

| 指標 | `soil_zero_wired_on`<br>全検証 `n=5` / **ホールドアウト `n=4`** | `soil_zero_wired_ablated`<br>全検証 `n=6` / **ホールドアウト `n=5`** | `soil_unwired_on`<br>全検証 `n=6` / **ホールドアウト `n=5`** |
|---|---|---|---|
| 検証済（生存）数 | 5 (5)［s4 `bond_limit`］ / **4 (4)** | 6 (6) / **5 (5)** | 6 (6) / **5 (5)** |
| 累計採餌 `cumulative_intake` | 57,318.1 [4,753.1] / **57,707.8 [4,289.5]** | 54,932.0 [1,693.3] / **55,124.8 [1,502.5]** | 58,082.8 [3,015.8] / **58,675.6 [1,240.5]** |
| 出生数 `agent_births` | 1,545.0 [37.0] / **1,528.5 [212.2]** | 1,754.5 [140.8] / **1,763.0 [181.0]** | 1,875.0 [89.2] / **1,875.0 [119.0]** |
| `birth_overlap` 拒否率 | 0.547 [0.054] / **0.563 [0.052]** | 0.542 [0.092] / **0.521 [0.108]** | 0.585 [0.052] / **0.574 [0.041]** |
| 飽和率 `max_cells_cap_hit_rate` / `cell_limit` 拒否 | 0.0000 [0.0000] (s5: 0.0107, 735) / **0.0000 [0.0027]** | 0.0000 [0.0000] (0) / **0.0000 [0.0000]** | 0.0000 [0.0000] (0) / **0.0000 [0.0000]** |
| 最終 Agent NN 距離 / 占有タイル | 1.350 [0.072] / 66.0 [3.0] ｜ **1.382 / 65.0** | 1.304 [0.064] / 64.5 [3.2] ｜ **1.319 / 64.0** | 1.368 [0.030] / 64.0 [12.5] ｜ **1.361 / 63.0** |
| **条件付き機能走化性 `repro_alignment`** | **-0.0502 [0.0322]** / **-0.0370 [0.0339]** | -0.0013 [0.0473] / **-0.0166 [0.0530]** | 0.0000 [0.0000] / **0.0000 [0.0000]** |
| 条件付き機能走化性 `bud_alignment` | +0.0015 [0.0808] / **+0.0362 [0.0786]** | +0.0405 [0.0447] / **+0.0397 [0.0590]** | 0.0000 [0.0000] / **0.0000 [0.0000]** |
| 実効 `{22..24}` 直接 / 状態媒介到達 (full) | 1.000 / 1.000 ｜ **1.000 / 1.000** | 1.000 / 1.000 ｜ **1.000 / 1.000** | 0.047 [0.093] / 0.060 [0.180] ｜ **0.016 / 0.016** |
| 実効由来到達（`seeded` 由来 / `de_novo` 由来） | 1.000 / 0.000 (s0: 1.0) ｜ **1.000 / 0.000** | 1.000 / 0.024 ｜ **1.000 / 0.031** | 0.000 / 0.060 ｜ **0.000 / 0.016** |
| シード `reproduce` 辺 4 状態（Neg / Pos / Zero / Abs） | **0.48 / 0.07 / 0.00 / 0.40** ｜ **0.46 / 0.17 / 0.00 / 0.38** | 0.33 / 0.46 / 0.00 / 0.06 ｜ **0.33 / 0.46 / 0.00 / 0.07** | 0.00 / 0.00 / 0.00 / 1.00 ｜ **0.00 / 0.00 / 0.00 / 1.00** |
| 実払維持費 / cell-interval | 0.429 [0.045] / **0.420 [0.030]** | 0.509 [0.038] / **0.502 [0.027]** | 0.498 [0.030] / **0.486 [0.024]** |
| Tank B 分化 Agent 率（対照インタープリタリセット併設） | 0.197 [0.218] / **0.224 [0.280]** | 0.171 [0.195] / **0.231 [0.187]** | 0.167 [0.103] / **0.170 [0.048]** |

- **事前宣言機能走化性基準判定（`passed=False`）:** 全検証ペア 5 seed（`0, 1, 2, 3, 5`）で `soil_zero_wired_on` 中央値 `-0.0502 < -0.05` を僅かに満たしたものの、`soil_zero_wired_ablated` より厳密に負となったペアは **`3/5`**（`s0: -0.0695 vs +0.0139`, `s1: -0.0502 vs -0.0316`, `s3: -0.0559 vs +0.0214`；非成立 `s2: -0.00004 vs -0.0166`, `s5: -0.0237 vs -0.0747`、s4 欠損）で `>= 4/6` 未達。サンプル外ホールドアウト `1..5`（`n=4` ペア）では ON 中央値 `-0.0370` vs Ablated `-0.0166`、厳密に負は **`2/4`**（`s1, s3`）であった。

#### Stage-2 多摂動因果遮断内訳（400 区間, `speed=0.80`, 全 102 腕, 失敗・タイムアウト 0）

| 条件 | 対象集合 | `adaptive_olfaction` | `neutral_hitchhiking` | `deleterious_olfaction` | `no_active_olfaction_edges` (seed) | `assay_failed` |
|---|---|---:|---:|---:|---:|---:|
| `soil_zero_wired_on` | 全検証 (`0,1,2,3,5`) | **1** (`s3/rep_1`) | 9 | 0 | 0 | 0 |
| `soil_zero_wired_on` | **ホールドアウト (`1,2,3,5`)** | **1** (`s3/rep_1`) | 7 | 0 | 0 | 0 |
| `soil_unwired_on` | 全検証 (`0..5`) | 0 | 7 | 0 | 2 (`[4, 5]`) | 0 |
| `soil_unwired_on` | **ホールドアウト (`1..5`)** | 0 | 5 | 0 | 2 (`[4, 5]`) | 0 |

- **観察（事実）:**
  - **Part A 機構証明の頑健性:** `11×11` 動的土壌モザイク下では、`speed=0.35`（`19.5` 倍）だけでなく `speed=0.80`（`17.6` 倍、`15,666.1 vs 888.8`、出生 `346 vs 56`、Ablated は区間 `189` で絶滅）でも手作りプルーム回避個体が明確な生存・採餌差を生んだ。
  - **シード済み生殖辺の符号偏りと個別適応系統の実在:** `soil_zero_wired_on` ではシード済み `reproduce` 辺の正重み（プルーム中心へ向かう上勾配方向）が `0.07`（ホールドアウト `0.17`）へ強く抑えられ、代わりに負重み `0.48`（ホールドアウト `0.46`）および `split` による直接辺消失 `0.40`（ホールドアウト `0.38`）へ偏った（`soil_zero_wired_ablated` は `Neg/Pos/Abs = 0.33 / 0.46 / 0.06` でほぼ対称）。さらに Stage-2 因果遮断では **ホールドアウト `soil_zero_wired_on/seed_3/rep_1`** が `adaptive_olfaction` と判定された（4 辺すべて `seeded` 由来［`23->30 (+2.11)`, `23->42 (-0.68, split)`, `24->31 (-1.58)`, `24->35 (-0.79)`］、条件付き機能プローブ `repro_alignment=-0.0627, bud_alignment=-0.1215`、`mean_on=5,825.5 vs mean_off=5,099.4`, **`Δ=+726.1 / +14.2%`**, 3/3 独立摂動すべてで `ON > OFF`［`+759.8 / +963.9 / +454.7`］かつ全摂動 400 区間生存・占有タイル `+1〜+3`；ただし最終集団での `surviving_count=1` の少数系統）。なお `s1/rep_1` も 3/3 摂動 `ON > OFF`（`+693.9 / +4.4%`）だったが相対差 `< 10%` のため事前基準どおり `neutral_hitchhiking` となった。
  - **集団レベル優位および未配線発見の不在:** 事前宣言機能走化性基準は `passed=False`（全検証 `3/5`・ホールドアウト `2/4`・ホールドアウト中央値 `-0.0370`）であり、集団レベルの累計採餌・出生数・`birth_overlap` 拒否率・占有タイル数でも `soil_zero_wired_on` が `soil_zero_wired_ablated` を明確に上回る証拠は得られなかった。`soil_unwired_on` は実効 `{22..24}` 到達中央値 `0.047`（ホールドアウト `0.016`）、機能走化性 `0.0000`、Stage-2 `adaptive_olfaction = 0`（2/6 seed は実効辺なし）にとどまった。
  - **非飽和維持と大型体 `bond_limit` 露出:** 16/17 検証ランで飽和率 `0.0000` を維持した一方、増幅変異スケール下で大型 P2 骨格多細胞体が出現し、生態 1/18 ラン（`soil_zero_wired_on seed=4`）と Tank A 5 腕で `bond_limit` を踏んだ。
- **解釈（観察との分離）と限界:**
  - **正重み排除は働くが集団優位には至らない構造:** `soil_zero_wired_on` の生殖辺正重み排除（`0.07 vs 0.46`）とホールドアウト `s3/rep_1` の `adaptive_olfaction`（`+14.2%`, 3/3 勝利）は、化学場勾配に対する純化選択と個別の適応的走化性創発が本世界で実際に機能することを示す。しかし `speed=0.80` の受動分離キックが非嗅覚個体の拡散と生存（6/6 全生存、占有 ~65 タイル）を依然支えるため、無性生殖・1,500 区間では「正重みの有害系統を落とす」弱選択にはなっても、集団全体を支配する 2D 負走化性へは固定しきれなかった。一方、`speed=0.35` へ弱めると未適応始祖自体が局所土壌枯渇で絶滅するジレンマ（初回パイロット）が露呈した。
  - **無性探索の構造障壁と次段への示唆:** `soil_unwired_on` で 2D 走化性辺の自律発見が 0 件に留まったこと、および `zero_wired` でも有益な複数辺・状態回路の組合せが集団へ速やかに固定しなかったことは、無性変異のみでの多辺協調探索の限界を示唆する。次段（スライス 5 候補）としては、(a) **NEAT 局所交配（有性組換え）の共有生態系還流**による多辺モジュール結合の促進、(b) **細胞膜物理反発力（$\mathbf{F}_{\text{rep}}$）の局所触覚知覚**という別モダリティの検証、(c) **補助トラック（孤立アリーナ）での表現刷新と大型多細胞体 `bond_limit` 安定性検証**のいずれかを 1 変更 1 診断で設計する根拠が揃った。
  - **限界:** `seed=4` 物理失敗により `soil_zero_wired_on` の検証サンプル数が `n=5`（ホールドアウト `n=4`）へ減少し、固定背景条件（`11×11` 土壌＋`max_age=100`＋増幅変異）内の複数要因は分離していない。
- **成果物と検証:**
  - 初回案 A パイロット保全: `outputs\lowkick_olfaction_slice4_pilot_s0\`（`pilot_gate.passed=False`, 無改変保全）。
  - 改訂案 2 再パイロット保全: `outputs\lowkick_olfaction_slice4_pilot_opt2_s0\`（`pilot_gate.passed=True`）。
  - 本番 `outputs\lowkick_olfaction_slice4_opt2_v1\`: `suite_manifest.json`、`suite_summary.json`（全 seed＋`holdout_summary` 併記）、`developmental_assays.json`、`stage2_ablations.json`、`lowkick_olfaction_comparison.png`（4 パネル図・視覚確認済み）、`README.md`、`part_a/`（`part_a_summary.json`, `part_a_mechanism.png`［4 パネル図・視覚確認済み］, 3 腕ディレクトリ）、全 18 ラン（`runs/<condition>/seed_<k>/`, `seed_4/failure.json` 含む）、全 102 Stage-2 遮断腕（`stage2_ablations/`）。
  - テスト: `tests\test_lowkick_olfaction_evolution.py`（設定往復・条件契約・`zero_wired` 20 ステップ無変異軌道一致と非ゼロ副産物入力確認、`strip_zero_weight_edges` と `w=0` 分割デッドエンド剪定・`select_effective_stage2_representatives`、`split`→同座標再 `add` の `seeded`/`de_novo` 厳密由来追跡、`probe_functional_chemotaxis`［始祖 0.0・手作り負・状態媒介非ゼロ・`gaussian` 罠検出・`bud`/`reproduce` 分離・ゼロベクトルガード］、Stage-2 逐次/並列 Job Object パリティ＋メタデータ＋再マップ解釈器、Part A `speed=0.80` 土壌パリティ、3 条件×2 seed×40 ステップ スモーク［`holdout_summary`・`workers=1/2` `--analyze-only` パリティ・メタデータ改ざん除外・飽和/欠損/非乖離パイロットゲート・`FileExistsError`］）。全リポジトリ `$env:MPLBACKEND='Agg'; python -m pytest -q` → **919 passed**（既存 913 件無変更・回帰ゼロ確認）。

---

## 戦略 D 生態系トラック スライス 5（M1-a）: 局所任意有性生殖 NEAT と InterpreterGenome 組換え

**状態:** 承認済み・完了（`outputs\local_mating_slice5_v1`, Part A 通過＋Part B `17/18` 検証通過・`acceptance.passed=False`；ユーザー決定［案 a］により `asexual_neat_control` seed 3 の決定論的 `bond_limit` 失敗を隠蔽・再実行せず完了証拠として確定記録；二層ハイブリッド戦略［戦略 D］生態系トラック第 5 スライス完了；**注: 本スライスの `LocalMatingConfig` 交配則は暫定的な実験機構であり、確定した世界法則のデザインではない**）  
**問い:** Step 1〜2 で検証済みの NEAT 歴史的革新番号（`InnovationTracker` / `NEATGenome` / `crossover` / `compatibility_distance` / `speciate`）および `InterpreterGenome` 相同スロット組換え（`crossover_interpreter`）を、外部選択なしの共有有限生態系 `SharedLifecycleWorld` へ opt-in の暫定局所任意有性生殖（`LocalMatingConfig`）として還流したとき、(Part A・決定論的組換え機構実証) 互いに補完的な 1D 化学勾配辺のみを持つ 2 始祖から、無変異のまま局所交配単独で 2D 二重辺組換え体が決定論的に生成・機能発現するか、(Part B・記述的進化比較) スライス 4 改訂案 2 の固定背景（`11×11` 動的土壌モザイク×`speed=0.80`×増幅変異スケール×未配線始祖）の下で、無制限局所交配（`mating_local`）・互換距離制限付き種分化交配（`mating_speciated`, 厳密 `delta < 0.75`）・NEAT 無性対照（`asexual_neat_control`, `r_mate=0.0`）の 3 条件は、組換え動態・革新/種多様性・多細胞分化・新規嗅覚獲得においてどのように異なるか。  
**証拠レベルと因果主張の境界:**
- **暫定的な実験機構の位置づけ（確定した世界法則デザインではない）:** 本スライスで導入した `LocalMatingConfig`（距離 `mating_radius` 内の他 Agent 探索＋`compatibility_distance < threshold` 互換フィルタ）は、有性組換えと生殖隔離が生態系の革新・分化動態を実際に変えるかを検証するための**暫定的な実験機構（experimental scaffolding）であり、確定したボトムアップ世界法則のデザインではない**。将来的には物理接触、Field 媒介の配偶子・胞子、行動媒介の交配要求など、よりボトムアップな交配機構へ置換し得る前提で位置づける。
- **Part A（機構実証・非進化優位）:** 無変異・縦配置 2 始祖（`((0.0, -0.6), (0.0, 0.6))`）での決定論的組換え機構証明であり、有性生殖の進化的優位性の証拠ではない。
- **Part B（記述的比較）:** 3 条件 × 6 seed (`0..5`) × `1,500` 区間（検証通過 `17/18` 本＋独立リプレイ全件一致＋2,516 腕 Tank A/B＋72 腕 Stage-2）の記述的比較として設計・評価しており、恣意的な単一仮説合否ゲートは置かない（ただし `asexual_neat_control` の `sexual_births == 0` はパイロット・本番双方の受入ゲートで厳格強制）。
- **母系第 1 親系統の注記:** 2 始祖実行時の時系列 `founder_i_*` および `shared_scarce_tiles` と系統の `founder_agent_id` は、既存仕様どおり**第 1 親（出産側・母系 `parent_agent_id`）のみ**を追跡する。両親由来の系譜は `lineage.json`・`events_lifecycle.json`・`final_snapshot.json["agents"]` の `second_parent_agent_id` に記録する。
- **近親交配（kin mating）の注記:** 共通背景では `separation_distance = 1.5 < mating_radius = 2.0` であるため、直前に分裂した親子や近縁個体も交配半径内に入り得る。よって単なる `sexual_births` を遠縁交配（outcrossing）と同一視せず、`heterozygous_sexual_births`（`parent_a != parent_b`）、`nonshared_edges_inherited`（交配後子孫と相手 `parent_b` の双方で有効かつ母系 `parent_a` では有効でなかった接続革新数）、および `partner_compatibility_distance` 分布を明示報告する。

### コア・ハーネス契約（opt-in・`mating_config=None` 完全後方互換）

- **不変ファイル:** `simulation\cppn.py`、`simulation\interpreter_genome.py`、`simulation\physics\`、`ResourceGrid` は一切変更せず、Step 1〜2 の公開 NEAT / `InterpreterGenome` 関数群をそのまま再利用した。
- **`simulation\shared_lifecycle.py`（T1）:**
  - `LocalMatingConfig(mating_radius: float = 2.0, crossover_prob: float = 1.0, compatibility_config: CompatibilityConfig | None = None)`（frozen dataclass, `to_dict()` / `from_dict()`、`preference` 欄なし・常に `"equal"`）。有限非負 `mating_radius`・`0 <= crossover_prob <= 1`・`CompatibilityConfig | None` を検証。
  - `LifecycleAgent`: opt-in `neat_genome: NEATGenome | None = None` を `__init__` と `inherit_offspring(..., neat_genome=None, generation=None)` へ追加（`second_parent_agent_id` は `LifecycleAgent` に保持せず `self._agent_lineage` のみで単一管理）。**単一ソース不変条件:** `neat_genome is not None` のときは `__init__` 内で `neat_genome.to_cppn()` を 1 回だけ導出し、明示 `genome` との併用および `inherit_offspring` での `genome=` 上書きを `ValueError` で拒否する。
  - `SharedLifecycleWorld(..., mating_config: LocalMatingConfig | None = None)`: 有効時は `birth_profile_mutation_prob == 0.0`・`metabolism_mutation_prob == 0.0` を要求し、`self.innovation_tracker = InnovationTracker(expected_inputs, expected_outputs, founder_output_ids)` を生成して始祖を `NEATGenome.from_cppn` で変換する。
  - **決定論的パートナー選択・RNG・交配順序（`_finish_spawn` のエネルギー/上限/重複拒否通過後のみ実行；`_reserve_spawn` では呼ばない）:**
    - 純粋ヘルパー `_select_mating_partner_from_candidates(...)` が、親出産細胞から距離 `<= mating_radius`（境界含む）の他 Agent 生存細胞を `agent_id` で最小距離集約し `(min_dist, partner.agent_order)` 昇順で整列する。互換距離 `delta = compatibility_distance(parent_neat, partner_neat, dist_cfg)` を常時算出し、`compatibility_config is not None` 時は厳密 **`delta < threshold`**（`simulation\cppn.py:1830` と一致）を初めて満たす候補を採用し、不適合候補ごとに `incompatible_mating_skips` を加算する（適合候補不在でも記録）。
    - 独立 RNG `_mating_rng(child_agent_order)`: `np.random.default_rng(np.random.SeedSequence([self.seed, 0x4D415445, child_agent_order]))`（`'MUTA'`, `'STRU'`, `'INTR'`, `'BPRO'`, `'META'` から完全分離）。
    - 適合パートナー取得後に `mate_rng.random() < crossover_prob` で交配判定し、成立時は `crossover(parent_a, parent_b, mate_rng, preference="equal", max_hidden=..., max_enabled_connections=...)`（`parent_a`＝出産母系親）、両親とも `InterpreterGenome` 保有時は `crossover_interpreter(...)`、`child_generation = max(gen_a, gen_b) + 1` を適用。直後に `pre_mutation_hidden` / `pre_mutation_enabled_connections` を記録してから `NEATGenome.mutate` → `NEATGenome.mutate_structure(..., self.innovation_tracker)` → `InterpreterGenome.mutate` の順に実行する。
  - **厳密ガードとコード隔離・既知の結合メモ（`if self.mating_config is not None:`）:** 暫定交配則は厳格な opt-in であり、既定 `mating_config=None` では `snapshot()`・`lineage`・`events` のキー集合および Step 3-C ゴールデン SHA-256 ダイジェストをビット単位で不変に保つ。実装上、交配探索と組換えは `_select_mating_partner_from_candidates` および `_finish_spawn` の `mating_config is not None` 分岐内に隔離されている（`cppn.py`・`interpreter_genome.py`・`physics\`・`ResourceGrid` は無変更）。一方で、現状 `mating_config is not None` が `SharedLifecycleWorld` 内で `NEATGenome`＋`InnovationTracker` を有効化するスイッチも兼ねており（そのため `asexual_neat_control` は `mating_radius=0.0` を指定している）、将来の交配機構へ `LocalMatingConfig` を置換する際は `NEATGenome` 追跡の有効化スイッチと交配則を分離する設計課題がある点を明記する。有効時も `snapshot()` には `mating_config` とコンパクトな `innovation_tracker_summary`（`next_node_id`, `next_innovation`）および各 Agent の `second_parent_agent_id` のみを載せ、全 `neat_genome` や `innovation_tracker.to_dict()` は載せない。
- **`experiments\shared_lifecycle\ecology.py`（T2）:**
  - `mating_config` 引回しに加え、`verify_replay=True` 時に `replay_world.innovation_tracker.to_dict() == world.innovation_tracker.to_dict()` を検証。
  - 構造変異 3-way 照合は `mating_config is None` 経路を無変更に保ち、`mating_config is not None` 時のみ `pre_mutation_hidden` / `pre_mutation_enabled_connections` からの増分 `(dh, dc)` と `agent_birth`・時系列を 3-way 照合（無性 NEAT 出生では `pre_mutation_* == parent_lineage` も追加検証し、有性・無性とも `mated` 集合を `lineage` と突合）。
  - `mating_config is not None` 時のみ `final_genomes.json` に `neat_genome`、`metadata.json` に `mating_config`、`summary` に 12 件の交配キー（`mating_radius`, `sexual_births`, `asexual_births`, `mating_rate`, `heterozygous_sexual_births`, `mean_partner_compatibility_distance`, `mean_nonshared_edges_inherited`, `incompatible_mating_skips`, `total_innovations`, `max_total_connections_observed`, `skipped_cycle_innovations_total`, `skipped_limit_innovations_total`；0 出生／0 有性時は `None` で `NaN`/`0.0` 偽装なし）を出力。
- **`experiments\shared_lifecycle\local_mating_evolution.py`（T3）:**
  - `LowKickOlfactionConfig` のサブクラスではなく**コンポジション** `LocalMatingEvolutionConfig` を採用し、`base_config = LowKickOlfactionConfig(stage2_max_lineages_per_run=1)` を明示設定（最大 Stage-2 腕数 `3 条件 × 6 seed × 1 代表 × 3 摂動 × 2 = 108` 腕、パイロット解析上限 `<= 20.0 min`）。スライス 4 の `_precompute_assay_arms_parallel`・`_execute_stage2_arms_parallel`（`_run_slice4_worker`）へ `cfg.base_config` を渡してそのまま再利用。
  - NEAT 分割は `"disabled"` を用いるためスライス 4 の `"removed"` 由来ウォーカーは呼ばず、`NEATConnectionGene.innovation` 多様性（`total_innovations`, `unique_innovations_final`, `unique_enabled_innovations_final`）と空集団ガード付き `speciate(surviving_neats, CompatibilityConfig(distance_threshold=0.75))` による最終種数を集計。Part A・Part B・Stage-2 の全段で `metadata["mating_config"]` を検証（`--analyze-only` 含む）。
  - **Part B 固定背景と 3 条件（始祖 `minimal_hinged_bending_founder_25in()` 未配線 de novo, `1,500` 区間 × `6` seed `0..5` = 18 本）:** `11×11` 動的土壌モザイク（`regen=0.55`）・`evo_max_age=100`・`SeparationConfig(1.5, 0.80)`・`ByproductConfig(3.0, 0.0, 0.50, 0.15, 0.10)`・`CapabilityCostConfig`・`dt=0.005, repulsion=200.0, max_overlap=0.45, max_cells=128`・`weight_std=0.4, add_weight_range=3.0, max_hidden=12, max_connections=36`・`interpreter_slot_mutation_prob=0.005`。3 条件は `mating_local`（`r_mate=2.0`, フィルタなし）、`mating_speciated`（`r_mate=2.0`, `delta < 0.75`）、`asexual_neat_control`（`r_mate=0.0`）。

### Stage-0 パイロットゲート検証（`outputs\local_mating_slice5_pilot_s0`, 全通過）

- **実行コマンド:** `$env:MPLBACKEND='Agg'; python -u -m experiments.shared_lifecycle.local_mating_evolution --out-dir outputs\local_mating_slice5_pilot_s0 --pilot --assay-workers 6`（ディスク `79.8 MiB`）。
- **判定:** **`pilot_gate.passed=True`**（`reasons=[]`, `mating_speciated_filter_untriggered=False`）。
  - Part A（500 区間, `4.97s`）通過（無性二重辺組換え `0` vs 局所交配 `33`、probe `-0.932`・4 勾配すべて `< 0`）。
  - Part B seed 0（3/3 完走・生存・`replay=True`・`cap_hit_rate=0.0`・保存誤差 $\le 5.63\times 10^{-11} \le 5\times 10^{-10}$・維持費会計通過）: `mating_local`（`52.1s / replay 58.7s`, `sexual=1,164`, 互換距離中央値 `0.466`［IQR `0.247..0.899`, mean `0.596`, max `2.469`］）、`mating_speciated`（`52.9s / replay 55.9s`, `sexual=1,363`, **`incompatible_mating_skips=921`**［`delta < 0.75` 正常発火］）、`asexual_neat_control`（`39.7s / replay 44.2s`, `sexual=0`）。
  - 6 ワーカー解析 `120.23s`（Stage-2 実測 18 腕 `18.40s`, `max_assay_arm=4.33s <= 15.0s`, `max_stage2_arm=12.18s <= 60.0s`）、18 本外挿解析 **`11.72 min <= 20.0 min`**・外挿総時間 **`42.16 min <= 120.0 min`**。

### 本番 18 本実行結果（`outputs\local_mating_slice5_v1`, `17/18` 検証通過・`acceptance.passed=False`）

- **実行コマンドと運用実績:**
  - `$env:MPLBACKEND='Agg'; python -u -m experiments.shared_lifecycle.local_mating_evolution --out-dir outputs\local_mating_slice5_v1 --assay-workers 6`（Part A `5.08s`＋Part B 本試行計 `977.6s`＋独立リプレイ計 `1,009.7s`＋6 ワーカー解析 `753.1s`［Tank A 1,258 腕＋Tank B 1,258 腕＝2,516 腕、単一腕最大 `6.38s`＋Stage-2 72 腕 `154.9s`、単一腕最大 `31.09s`］＝総実行時間約 `45.8 分`、ディスク `418.3 MiB`）。
- **技術的検証と `1/18` 決定論的物理失敗の透明記録:**
  - **`acceptance.passed=False`（`17/18` 検証通過・失敗 1 件）:** 唯一の失敗は **`asexual_neat_control` seed 3** で、制御区間 `1461/1500`（`t=146.115`）に `failure_reason='bond_limit'`（`bond_limit (after): cell-001897, cell-001901`, `max_bond_ratio=2.2`）で決定論的停止した（`replay_exact_match=True`, 保存誤差最大 `resource=1.09e-10 / cell=5.30e-11`, `final_cells=75, births=1,453, sexual_births=0, max_cells_per_agent_observed=16, max_hinges=20`）。スライス 4 改訂案 2（`seed=4` `bond_limit`）と同じ背景物理レジームにおける大型多細胞体での結合伸長上限ヒットであり、ユーザー決定（案 a）により隠蔽・再実行せず `17/18`・`acceptance.passed=False` として確定記録した。
  - **孤立タンク非タイムアウト失敗の透明記録:** Tank A / Tank B 全 2,516 腕および Stage-2 全 72 腕でタイムアウト `0`・`unexpected_reproduce == 0`。非タイムアウト `bond_limit` は `mating_speciated` で Tank A `6` 腕・Tank B `1` 腕、`asexual_neat_control` で Tank A `4` 腕・Tank B `0` 腕、`mating_local` で `0 / 0` 腕が発生し、いずれも `ok` 統計から分離して集計した。
  - **検証通過 17 本の整合性:** 全 17 本（`mating_local` 6/6, `mating_speciated` 6/6, `asexual_neat_control` 5/6）で `1500/1500` 完走・`replay_exact_match=True`（`innovation_tracker` 一致含む）・`non_stem_agent_births == 0`・`cumulative_intake_b == 0.0`・維持費会計検証全通過・全段 `metadata.json`（`mating_config` 含む）一致・保存誤差最大 `resource=1.75e-10 / cell=1.86e-10`（全件 $\le 10^{-9}$）・`max_cells_cap_hit_rate == 0.0000`（全 17 本）・Tank A 等方解析残差最大 `7.28e-15`（436 `ok` ペア）・Tank B 端非接触（最大 `47.58 < 55.8`）。`asexual_neat_control` は全本で `sexual_births == 0`、`mating_speciated` は全 6/6 seed で `incompatible_mating_skips > 0`（`filter_untriggered_seeds == []`）、両有性条件とも `recombination_practically_unexercised_seeds == []`。

#### Part A 決定論的組換え機構実証結果（`outputs\local_mating_slice5_v1\part_a`, 500 区間, 無変異, 縦配置 2 始祖, `passed=True`；進化優位性の証拠ではない）

| 腕 | `r_mate` | 総出生 | 有性出生（異型） | 正規二重辺組換え体出生（初出区間） | `replay_exact_match` | 保存誤差最大 (res / cell) |
|---|---:|---:|---:|---:|---|---:|
| `part_a_asexual_neat` | 0.0 | 42 | 0 (0) | **0** (—) | `True` | `1.14e-12 / 2.30e-12` |
| `part_a_local_mating` | 2.0 | 33 | **27** (2) | **33** (`t=3`) | `True` | `1.02e-12 / 8.81e-13` |

- **条件付き機能走化性プローブ（`probe_functional_chemotaxis`, Profile 0 幹細胞 4 合成勾配）:**
  - Founder A（`23->34: -6.0` のみ）: 全体 `-0.4557`（`+x: -0.8750, -x: -0.9478, +y: +0.8600, -y: -0.8600`）
  - Founder B（`24->35: -6.0` のみ）: 全体 `-0.4763`（`+x: +0.5004, -x: -0.5004, +y: -0.9204, -y: -0.9850`）
  - 正規二重辺組換え体（`23->34`＋`24->35`）: 全体 **`-0.9320`**（`+x: -0.8750, -x: -0.9478, +y: -0.9204, -y: -0.9850`；4 勾配すべて `< 0.0` かつ `min(A, B) - 0.1` 未満を達成）。

#### Part B 記述的比較（1）：組換え動態と NEAT 革新・種多様性（検証通過ランの per-seed 中央値［IQR］）

| 指標 | `mating_local` (`n=6`, 生存 `5`) | `mating_speciated` (`n=6`, 生存 `6`) | `asexual_neat_control` (`n=5`, 生存 `5`［s3 `bond_limit`］) |
|---|---|---|---|
| 有性出生 `sexual_births` / 交配率 `mating_rate` | 814.5 [268.8] / **0.942** [0.019] | **1,138.0** [171.8] / 0.872 [0.053] | **0.0** [0.0] / **0.000** [0.000] |
| 異型有性出生 `heterozygous_sexual_births` | 814.5 [268.8] (100%) | 1,138.0 [171.8] (100%) | 0.0 [0.0] |
| 相手互換距離 `mean_partner_compatibility_distance` | **0.508** [0.096] | **0.279** [0.016] | N/A |
| 継承非共有辺 `mean_nonshared_edges_inherited` | **0.955** [0.247] | 0.433 [0.125] | N/A |
| 不適合スキップ `incompatible_mating_skips` | 0.0 [0.0] | **408.5** [385.5] (全 6/6 発火: `339..921`) | 0.0 [0.0] |
| `InterpreterGenome` 異型組換え回数 | 453.0 [275.2] | 445.5 [160.8] | 0.0 [0.0] |
| 累計革新数 `total_innovations` | 143.5 [32.8] | 215.5 [33.0] | **224.0** [18.0] |
| **最終ユニーク革新 `unique_innovations_final`** | 54.0 [16.2] (`0..63`) | **69.5** [4.8] (**`60..79`**, 非重複 +44.8%) | 48.0 [2.0] (`43..58`) |
| 最終有効革新 `unique_enabled_innovations_final` | 49.5 [13.5] | **65.0** [5.2] | 45.0 [3.0] |
| 最終種数 `final_species_count`（`delta < 0.75`） | 3.0 [0.8] (`0..6`) | **5.0** [0.0] (`5..7`) | **6.0** [2.0] (`5..7`) |
| 最大種占有率 `final_largest_species_fraction` | 0.556 [0.136] (`n=5`) | 0.433 [0.254] (`n=6`) | 0.397 [0.073] (`n=5`) |
| 最大総接続 `max_total_connections_observed` / 無効辺平均 | **47.0** [3.8] / **8.95** [3.09] | 41.0 [4.2] / 7.71 [2.56] | 27.0 [2.0] / 2.62 [2.70] |
| 上限スキップ `skipped_limit_innovations_total`（cycle） | **117.0** [536.2] (max `1,098`; cycle `0`) | **0.0** [1.5] (max `4`; cycle `0`) | 0.0 [0.0] (cycle `0`) |
| Rarefied Genomes / Interps (`k=10`) | 10.00 / 7.03 [0.69] (`n=5`) | 10.00 / 6.76 [0.87] (`n=6`) | 10.00 / 6.08 [0.51] (`n=5`) |

#### Part B 記述的比較（2）：生態・多細胞分化・ボディプラン・嗅覚・Stage-2

| 指標 | `mating_local` (`n=6`, 生存 `5`) | `mating_speciated` (`n=6`, 生存 `6`) | `asexual_neat_control` (`n=5`, 生存 `5`) |
|---|---|---|---|
| 生存数（絶滅詳細） | 5/6（s4 が `t=1182` で絶滅） | **6/6** | 5/5（s3 は `t=1461` `bond_limit`） |
| 累計採餌 `cumulative_intake` | 50,239.3 [6,628.0] | **57,539.7** [2,157.5] | 56,438.8 [1,487.4] |
| 総出生 `agent_births` / `birth_overlap` 拒否率 | 848.5 [321.2] / 0.630 [0.041] | 1,284.5 [277.5] / **0.531** [0.088] | **1,563.0** [182.0] / 0.571 [0.086] |
| 飽和率 `max_cells_cap_hit_rate` | 0.0000 [0.0000] | 0.0000 [0.0000] | 0.0000 [0.0000] |
| Tank B 分化率 `tank_b_frac_differentiated` | **0.700** [0.193] (`n=5`) | **0.653** [0.322] (`n=6`) | 0.455 [0.413] (`n=5`) |
| Tank B 5 区分集計 (`all_stem / P0+P1 / P0+P2 / 3-tissue / stemless`) | `51 / 8 / 51 / 15 (12.0%) / 0` (`n=125`) | `92 / 45 / 95 / 23 (9.0%) / 0` (`n=255`) | `171 / 25 / 54 / 6 (2.3%) / 0` (`n=256`) |
| Tank A 平均 `rft_disp` | 0.0068 [0.0533] (`n=5`) | 0.0133 [0.0195] (`n=6`) | 0.0032 [0.0311] (`n=5`) |
| 実効 `{22..24}` 嗅覚到達率 (full) | 0.964 [0.150] (`n=5`) | 0.382 [0.675] (`n=6`) | 0.017 [0.618] (`n=5`) |
| 条件付き機能走化性 `repro_alignment` / `bud_alignment` | `0.0000` [0.0181] (min `-0.155`) / `0.0000` | `0.0000` [0.0046] / `0.0000` | `0.0000` [0.0000] / `0.0000` |
| Stage-2 遮断 (`adaptive / neutral / deleterious / no_edge / failed`) | `0 / 4 / 0 / 1 (s3) / 0` | `0 / 5 / 0 / 1 (s4) / 0` | `0 / 3 / 0 / 2 (s1, s4) / 0` |

- **観察（事実）:**
  - **Part A:** 無変異 2 始祖から、無性対照では二重辺組換え体が `0/42` 件だったのに対し、局所交配では `t=3` で正規二重辺組換え体が初回誕生して計 `33/33` 件（うち有性 `27` 件、その後の無性増殖含む）生じ、4 合成勾配すべてで負の走化性整合（`-0.9320`）を示した。
  - **無制限局所交配（`mating_local`）の肥大・低下:** `mating_local` は全 6 seed で高い交配率（`0.942`）・大きい相手互換距離（`0.508`）・高い非共有辺継承（`0.955`）を示した一方、最大総接続 `47.0`・平均無効辺 `8.95`・上限スキップ中央値 `117.0`（最大 `1,098`）とトポロジが肥大し、最終種数 `3.0`・累計革新 `143.5`・出生数 `848.5`・採餌 `50,239` は 3 条件中最低、`seed=4` が `t=1182` で絶滅した。
  - **互換距離フィルタ（`mating_speciated`, `delta < 0.75`）の救済と革新保持増:** `mating_speciated` は全 6/6 seed で互換スキップが発火し（中央値 `408.5`, 範囲 `339..921`）、相手互換距離を `0.279` へ半減させ、`skipped_limit_innovations_total` を中央値 `0.0`（最大 `4`）へ抑えつつ **6/6 全 seed 生存**・3 条件中最高の累計採餌中央値（`57,539.7`）・最終種数 `5.0`（IQR `0.0`）を維持した。さらに最終生存集団が保持するユニーク革新数 `unique_innovations_final` は中央値 **`69.5`（範囲 `60..79`）** となり、`asexual_neat_control`（中央値 `48.0`, 範囲 `43..58`）に対して全生存 seed で範囲非重複のまま **+44.8%（約 +45%）** 高かった。
  - **多細胞分化率・3 組織ボディプランと新規嗅覚:** Tank B 分化率は両有性条件（`mating_local: 0.700`, `mating_speciated: 0.653`）および 3 組織体比率（`12.0%`, `9.0%`）が `asexual_neat_control`（`0.455`, `2.3%`）より高い中央値を示した（ただし `n=5..6` で seed 間 IQR `0.19〜0.41` と幅あり）。一方、未配線始祖からの de novo 嗅覚については実効 `{22..24}` 辺が 12/16 生存ランで出現したものの、Stage-2 因果遮断では **全 12 代表が `neutral_hitchhiking`、`adaptive_olfaction == 0`** であり、機能走化性プローブ中央値も全 3 条件で `~0.0` に留まった。
- **解釈（観察との分離）と限界:**
  - **無制限交配による構造的アウトブリーディング低下と種分化交配による緩和:** `preference="equal"` の無制限交配（`mating_local`）では異系統間の非共有辺が急速に和集合化して `max_connections=36` 上限・無効辺蓄積・機能破綻（繁殖低下・種数減・s4 絶滅）を招いたのに対し、厳密 `delta < 0.75` の局所互換フィルタ（`mating_speciated`）は異種間交配の破綻を抑止しつつ同種内での革新共有を維持し、無性系譜で起こりやすいクローン置換による革新喪失を減らした（結果として累計革新数は無性と同水準でも最終生存革新プールが約 +45% 大きく維持された）と整合する。
  - **新規 2D 嗅覚創発には不十分:** 局所交配＋種分化により最終革新プールと分化ボディプランは増えたものの、`1,500` 区間・`speed=0.80` の環境では新規（未配線）状態からの適応的化学走化性は 0 件であり、交配導入だけでは弱い空間選択圧や 1D 鎖・木構造身体制約を乗り越える新規感覚運動適応には至らないことが確認された。
  - **限界:** (1) `asexual_neat_control` seed 3 の `bond_limit` 停止により無性対照の検証サンプルは `n=5`（`acceptance.passed=False`）。(2) `LocalMatingConfig`（半径検索＋互換距離フィルタ）は暫定的な実験機構であり、確定した世界法則デザインではない（将来の物理接触・Field 媒介配偶子/胞子・行動媒介交配等へ置換する際は `mating_config is not None` と `NEATGenome`/`InnovationTracker` 有効化の結合も分離する）。(3) `separation_distance=1.5 < mating_radius=2.0` による近親交配混在は定量的には異型率 100%・互換距離 `0.279/0.508` で把握しているが、近縁交配禁止（最小距離下限）との比較は行っていない。(4) 分化率・`three_tissue` 増加は `n=5..6` の記述的傾向であり、因果確認にはさらなる統計検証や介入が必要。(5) 強 RFT 遊泳や OEE の証拠とはしない。
- **成果物と検証:**
  - パイロット保全: `outputs\local_mating_slice5_pilot_s0\`（`pilot_gate.passed=True`）。
  - 本番 `outputs\local_mating_slice5_v1\`: `suite_manifest.json`、`suite_summary.json`、`developmental_assays.json`、`stage2_ablations.json`、`part_a_mechanism.png`（視覚確認済み）、`local_mating_comparison.png`（視覚確認済み）、`README.md`、`part_a/`（`part_a_summary.json`＋2 腕）、全 18 ラン（`runs/<condition>/seed_<k>/`, `asexual_neat_control/seed_3/failure.json` 含む）、全 72 Stage-2 遮断腕（`stage2_ablations/`）。
  - テスト: `tests\test_shared_lifecycle.py`（7 件追加：決定論オラクル［`crossover` / `crossover_interpreter` `"first"`+`"second"` / `mutate` / `mutate_structure` / `InnovationTracker` 完全一致］、半径境界 `1.999/2.0/2.001`・同 Agent 除外・3 個体等距離タイブレーク、厳密 `<` 互換距離・スキップ加算、和集合上限 `skipped_limit_innovations`＋後続 `mutate_structure`、無変異有性・無性 NEAT 3-way 照合＋リプレイ `innovation_tracker` 一致、`mating_config=None` 厳密キー集合後方互換）および `tests\test_local_mating_evolution.py`（3 件追加：設定往復と `base_config.stage2_max_lineages_per_run==1`、Part A 縦配置 2 始祖組換え実証、3 条件×2 seed×40 step 直列/2 ワーカー並列一致＋Stage-2 `_run_slice4_worker` 稼働＋`--analyze-only`＋`FileExistsError` 保護）。全リポジトリ `$env:MPLBACKEND='Agg'; python -m pytest -q` → **929 passed**（Step 3-C ゴールデン SHA-256 含め回帰ゼロ確認）。

---

## 戦略 D 生態系トラック 摂食成長スライス: 出生時 2D 接着と食べて育つ水槽

**状態:** 承認済み・完了（`outputs\feeding_growth_v1`、判定 `increased`）
**問い:** 食べた量だけで選ぶと、枝分かれした大きな身体は集団の中で増えるか。無作為な順位付けより多く残るか。
**証拠レベル:** 外部選択への応答。自律生態系、形そのものの適応価値、OEE は主張しない。

### 背景と設計判断

- 保存済みの個体を並べた図鑑（`scripts\make_creature_catalog.py`）では、孤立アリーナ Slice 6〜12-R の王者 84 体のうち
  76 体が一本鎖、52 体が 7 細胞だった。生態系スライス 3〜5 の最終個体 2,355 体は 76% が単細胞だった。
- `MinimalOrganismWorld` 系では分裂のたびに energy が `(e - 1) / 2` になる。初期値 63 から先端だけが伸びる身体は
  7 細胞で止まる。運搬実験の細胞数上限は 16 だった。形の乏しさには、抗力だけでなく大きさの制限も効いていた。
- 接着を `SharedLifecycleWorld` へ加えた。餌・摂取・結合間輸送が既にあり、細胞数 64 と energy 63 の固定もないため、
  `BendingOrganismWorld` へ餌場を移すより変更が小さい。
- 障害物迂回（旧 Slice 13）は保留し、本スライスを先に行った。課題を足し続けるより、多様な身体が残る条件を
  確かめる方が目的に近いと判断したため。

### 接着の契約（opt-in・`adhesion_config=None` は従来と同一）

- `SharedLifecycleWorld(..., adhesion_config: AdhesionConfig | None = None)`。`tissue_bending=True` を要求し、
  この World が次数 4 を前提とするため `max_bond_degree` は 4 に限る。
- `bud` の確定時に、子と同じ Agent の近い細胞を `adhesion_bonds_for_new_birth` で結ぶ。`reproduce` では結ばない。
  同じ Agent なら、死で分かれた断片とも結びうる。別 Agent とは結ばない。
- 同じ区間の先の出生で親の次数が 4 に達した場合、後の予約は `degree_limit`、費用 0 で拒否する。
- 接着結合と、新しい三角形に触れる系統結合からはヒンジを作らない。規則は
  `simulation\bending_organism.py` の `lineage_bonds_for_hinges` を両 World で共用する。
- エネルギーは接着結合も通る。細胞の死で、その細胞の接着も消える。
- 入力 slot の順は `(max birth_order, 接着か, 相手の birth_order)`。系統の親が生きて結合している間は slot 0 が親になる。
- `snapshot()` の `adhesion_config` / `adhesion_bonds` と、`bud` イベントの `adhesion_bond_targets` は有効時だけ現れる。

### 実験契約（`experiments\shared_lifecycle\feeding_growth_evolution.py`）

| 項目 | 内容 |
|---|---|
| 個体 | 種 Cell 1 個、1 Agent、同質組織、生殖なし。22 入力・15 出力、Interpreter は既定配線に固定 |
| 餌場 | 15x15、容量 4.0、満量開始、再生 0.2/区間、摂取上限 1.0/細胞・区間 |
| energy | 初期 4.0、上限 8.0、維持 0.1、分裂 1.0、結合輸送率 0.25、0 で死亡 |
| 物理 | `dt=0.005`、`bond_normal_drag=6.0`、反発 200、`max_overlap=0.45`、`max_bond_ratio=2.2` |
| 観察 | 120 区間、細胞数上限 256 |
| 進化 | 集団 24、20 世代、親 8、交叉 0.75、480 評価/試行 |
| 条件 | `intake_ranking`（累計摂取量で順位付け）、対照 `random_ranking`（評価ごとの独立乱数）。種分けと交叉は共通 |
| seed | 100, 101, 102。餌場の条件は別の seed 0..11 の選択なし個体で決めた |

判定は最終時点でつながった最大の塊で行う。**大きな枝分かれ体**は、30 細胞以上で、系統結合の次数 3 以上の細胞を持つ個体とする。
「増えた」は、3 seed 中 2 つ以上で 24 体中 12 体以上になり、同じ seed の世代 0 と対照の最終世代の両方を上回ること。
形、細胞数、接着数は順位に使わない。

### 結果

| seed | 世代 0 | 最終（摂取量） | 最終（無作為） | 細胞数の中央値（摂取量 / 無作為） |
|---|---|---|---|---|
| 100 | 0 / 24 | **24 / 24** | 0 / 24 | 104 / 1 |
| 101 | 3 / 24 | **20 / 24** | 0 / 24 | 110 / 2 |
| 102 | 0 / 24 | **19 / 24** | 5 / 24 | 47 / 13 |

- 6 試行すべてが完走した。2,880 候補の保存データから形と集計を再計算して一致し、最終世代の最良 6 個体の再実行は
  摂取量・位置・結合・接着まで一致した。
- 物理失敗は `intake_ranking` の 1,440 評価中 11 件（すべて `bond_limit`）、`random_ranking` は 0 件。
- 最終世代の最大は 210 細胞。`intake_ranking` の最終世代に棒はなかった。
- 図では、餌場を埋める網状の身体が上位を占め、櫛状、くびれのある形、扇形も残った。

### 解釈と限界

- 最終世代の摂取量と細胞数の相関は 0.98 以上だった。この選択は「速く大きく育つこと」への選択であり、
  枝分かれそのものが有利だったとは言えない。
- 上位が餌場を埋める形に寄っているため、世代を重ねると似た形に収束する可能性がある。今回は 20 世代までしか見ていない。
- 3 seed の対応比較で、統計的有意性は主張しない。均一な餌場 1 種類、同質組織、生殖なしの結果である。
- 動きの役割、組織分化、他個体との競争、接着なしとの進化比較は調べていない。
- `outputs\` は Git 管理外なので、成果物は別の checkout にはない。

---

## 戦略 D 生態系トラック 環境分岐スライス: 餌の再生速度だけが違う 2 つの環境

**状態:** 承認済み・完了（`outputs\habitat_divergence_v1`、判定 `not_diverged`）
**問い:** 同じ祖先集団から、餌の再生速度だけが違う環境で、「動いて採る」生き方と「大きく広がる」生き方へ遺伝的に分かれるか。
**証拠レベル:** 外部選択への応答と、同じ環境で育てた比較。共存、自律生態系、選択なしとの差は主張しない。

### 背景と設計判断

- 長期目標（承認済み）は、網で餌場を覆う個体や、泳いで餌を採りに行く個体など、複数の戦略が 1 つの生態系で
  ボトムアップに現れて共存すること。本スライスはその 1 段目として、環境を分けて進化させた。
- **目標の行動を手組みした個体は祖先に使わない（承認済み）。** 進化で現れなくても代替にせず、結果として報告する。
  手組みの泳者は、環境や測り方の確認だけに使った。
- 分裂費用 8 は餌 1 区画の容量 6 より高い。安いと、先端が伸びて後ろが餓死する「伸びて進む」方法が最も得になり、
  動く意味がなかった。
- 生存時間では選ばない。維持費が最小の単細胞が最も長生きするため。
- 動きの役割は、育った後に動きを止めて測る。最初から止めると、育ち方への影響と区別できない。

### 実験契約（`experiments\shared_lifecycle\habitat_divergence_evolution.py`）

摂食成長スライスから変えたのは次だけである。入出力、接着、物理、変異、交叉、失敗の扱いは同じ。

| 項目 | 内容 |
|---|---|
| 環境（唯一の変数） | `slow`: 再生 0.005/区間、`fast`: 再生 0.1/区間 |
| 餌場 | 51x51、容量 6.0、満量開始、摂取上限 1.0/細胞・区間 |
| energy | 初期 100、上限 100、維持 0.03、分裂 8.0、結合輸送率 0.25、0 で死亡 |
| 観察 | 600 区間、細胞数上限 128 |
| 進化 | 集団 24、20 世代、累計摂取量で順位付け。無作為順位の対照は置かない |
| seed | 200, 201, 202。環境と閾値は別の seed 0..7 の個体と手組みの身体で決めた |
| 祖先 | 同じ seed の世代 0 は、両環境で同じ遺伝子型 |
| 測定 | 最終世代 144 体と世代 0 の 72 体を両環境で育てる。それぞれ通常と、200 区間で動きを止めた場合の計 864 回 |

- **動き依存度** = 1 - （停止時の 200 区間以降の摂取量）/（通常の 200 区間以降の摂取量）。
- **移動量** = 200 区間以降の 50 区間ごとに、開始時の最大の塊に属し終了時も生きている細胞の平均変位を取り、足した長さ。
  成長、死、全細胞が揃った回転は数えない。
- 分類は上から順に、判定不能（物理失敗など）、未発達（200 区間前に死滅、または以後の摂取量 10 未満）、
  動いて採る・移動型（依存度 0.5 以上、移動量 5 以上）、同・その場型（依存度 0.5 以上）、
  広がる型（依存度 0.5 未満、移動量 5 未満、30 細胞以上で棒でない）、その他。
- **遺伝的に分かれた**とするのは、3 seed 中 2 つ以上で次の両方を満たすとき。`slow` で育てた `slow` 由来の「動いて採る」が
  12 体以上で、`fast` 由来と世代 0 を上回る。`fast` で育てた `fast` 由来の「広がる」が 12 体以上で、同様に上回る。

### 結果

数は 24 体中。「動いて採る」は `slow`、「広がる」は `fast` で育てた数である。

| seed | 動いて採る（`slow` 由来 / `fast` 由来 / 世代 0） | 広がる（`fast` 由来 / `slow` 由来 / 世代 0） |
|---|---|---|
| 200 | 9 / 3 / 0 | **17** / 8 / 0 |
| 201 | 4 / 0 / 0 | **12** / 6 / 1 |
| 202 | 2 / 0 / 0 | **13** / 11 / 0 |

- **判定は `not_diverged`。** 「広がる」側の条件は 3 seed とも満たした。「動いて採る」側は差の向きがそろったが、
  どの seed も 12 体に届かなかった。
- **移動型は 0 体。** `slow` で動いて採る 15 体はすべて「その場型」だった。動きを止めない 432 回の測定で、移動量は最大 0.69 だった。
- 摂取量の中央値で見た局所適応は、`fast` では 3 seed とも地元由来が高かった。`slow` で地元由来が高かったのは seed 200 だけだった。
- `slow` で育てた `slow` 由来 72 体のうち 50 体が、600 区間までに死滅した。
- 物理失敗は進化中の各 480 評価のうち、`slow` 24 / 14 / 13 件、`fast` 59 / 110 / 123 件（すべて `bond_limit`）。
  `fast` で育てた最終個体の判定不能は、`fast` 由来 21 体、`slow` 由来 29 体。
- `fast` で育てた `fast` 由来の 35 体が細胞数上限 128 に達した。
- 祖先の一致、864 件の欠落・重複なし、故郷での再実行と進化記録の一致、代表 6 体の再現を確認した。

### 解釈と限界

- 同じ環境で育てても、由来による差が 3 seed で同じ向きに出た。遺伝的な違いは生じたとみられるが、
  「泳ぐ生き方と網に分かれた」とは言えない。`slow` の 1 位は 3 seed とも、最大 23〜33 細胞の身体をその場で動かして食べる個体だった。
- `slow` でも摂取量と最大細胞数の相関は 0.90〜0.99 だった。600 区間の摂取量で選ぶと、大きく育って周りを食べ尽くす個体が勝つ。
- 事後の使い捨て試行（判定には不使用、成果物なし）で、`slow` の観察を 1200 区間まで延ばした。各 seed の上位 5 体、計 15 体のうち
  14 体は 523〜862 区間で死滅した。手組みの泳者（10 細胞）は 600 区間の摂取量では負けるが、1101〜1165 区間まで生きた。
  泳ぎの利点は食べ続けられる時間に現れるという見方と合う。ただし泳者の摂取も 200 区間あたり 43〜58 で維持費 60 に届かず、泳者は 26 入力で本番の 22 入力とは違う。
- `fast` では判定不能が多く、壊れにくい身体への選択も同時に働いた可能性がある。上限 128 細胞も形に影響しうる。
- 12 体という基準は多数派になったかを見るもので、少数派として残る戦略は判定に現れない。3 seed で、統計的有意性は主張しない。
- `outputs\` は Git 管理外なので、成果物は別の checkout にはない。
- 事後の試行で、51x51 の餌場のまま維持費を下げて観察を延ばすと、泳者の重心は 1400 区間までに餌場の外へ出て、摂取がほぼ止まった。
  この条件を延長して使うときは、餌場の広さも見直す。

---

## 戦略 D 生態系トラック 乏しい環境スライス: 泳ぎが得になる餌場で泳ぎは進化するか

**状態:** 承認済み・完了（`outputs\swimming_niche_v1`、判定 `none_detected`）
**問い:** 泳ぐ方が多く食べられる環境で、食べた量だけで選ぶと、泳いで餌を採る個体が進化して集団の半数以上になるか。
**証拠レベル:** 外部選択への応答。自律生態系、共存、選択なしとの差は主張しない。

### 背景と設計判断

- 環境分岐スライスでは、600 区間の摂取量で選ぶと、大きく育って周りを食べ尽くす個体が勝った。そこで、餌が薄く、再生が遅く、
  食べ尽くした個体が飢えるまで観察する条件を探した。
- 使い捨ての試行（成果物なし）で、手組みの泳者は 2400 区間で 208〜349 食べて生き延び、選択なしの 192 体の最大は 156 だった。
  泳ぎが強いほど多く食べたが、泳ぎが弱いうち（96 以下）は、その場で食べる最良個体に負ける。
- 手組みの泳者は 26 入力、隠れノード 22 個で、本番の上限では表せない。過去のアリーナで進化した 48 体を結線を保って本番の
  22 入力・15 出力へ写すと、1 体（隠れノード 2 個）が泳者の基準を満たし、209 食べた。
- **手組みの泳者も、過去に進化した泳者も祖先に使わない（承認済み）。** 環境と閾値の確認だけに使った。
- 豊かな環境は同時に回さなかった（承認済み）。網が進化することは確認済みで、計算時間が大きく延びるため。
- 観察を 2400 区間へ延ばすと、前回の最終個体 144 体のうち 1 体で内部状態が発散した。試行を止めず、
  不適格（`non_finite_state`）として記録し、子を残させない。

### 実験契約（`experiments\shared_lifecycle\swimming_niche_evolution.py`）

環境分岐スライスから変えたのは次だけである。実行・測定・検証・再生は同スライスの関数を条件を渡して使う。

| 項目 | 内容 |
|---|---|
| 餌場 | 151x151、容量 3.0、満量開始、再生 0.002/区間 |
| energy | 維持 0.01（初期 100、上限 100、分裂 8.0、輸送率 0.25 は同じ） |
| 観察 | 2400 区間、細胞数上限 128 |
| 進化 | 集団 24、40 世代、累計摂取量で順位付け |
| seed | 300〜305。環境は別の seed の個体と手組みの身体で決めた |
| 測定 | 世代 0 と最終世代の全 288 体を、通常と 600 区間で動きを止めた場合の計 576 回 |

- **泳者**は環境分岐スライスの「動いて採る・移動型」と同じ基準で、600 区間以降を測る。食べる量が動きに依存し、正味の移動も
  あったことを意味する。移動が摂取の原因とまでは言わない。往復するだけの泳ぎは数えない。
- **自活した泳者**は、泳者のうち最後まで生き、600 区間以降の摂取量が請求された維持費以上の個体。判定には使わない。
- seed の基準は、最終世代の泳者が 24 体中 12 体以上で、世代 0 より多いこと。4 seed 以上で `repeated`、1〜3 で `some_seeds`、
  0 で泳者がいれば `below_criterion`、いなければ `none_detected`。設定・seed・世代が契約と違えば `indeterminate`。

### 結果

- **最終世代の 144 体に泳者はいなかった（6 seed とも 0 体）。** 世代 0 も 0 体。最終世代の移動量は最大 0.43。
- 摂取量の中央値は、世代 0 の 8〜26 から最終世代の 76〜109 へ増えた。最終世代の最大は 134〜177 で、手組みの泳者に届かない。
- 最終世代の 144 体のうち、2400 区間まで生きたのは 7 体だった（世代 0 は 144 体中 111 体で、多くはほとんど育たずに残った）。
- 不適格は 5,760 評価中 33 件（`bond_limit` 29、`non_finite_state` 4）。餌場の外へ出た個体はいなかった。
- 進化と測定は約 1.5 時間。576 件の欠落・重複なし、進化記録との一致、選択の値と摂取量の一致、代表 6 体の再現を確認した。

### 事後の探索（判定には不使用、スクリプトと動画は `outputs\swimming_niche_v1\posthoc`）

- 各 seed の摂取量上位 20 体と、最終身体が中心から 8 以上離れた個体、計 121 体を育て直すと、**1 体が泳者だった**
  （seed 302、第 5 世代、`g5:i8`）。5 細胞の鎖で、600 区間以降に 10.1 移動し、摂取量 123 はその世代の 1 位だった。
  途中で死滅して身体が残らず、摂取量も上位でない泳者は、この方法では見つからない。
- この個体は親に選ばれたが、子は 3 体だけで、摂取量は 36 / 47 / 56 だった。次の世代に泳ぎは残らなかった。
- 同じ個体から、重み・バイアス・活性化関数の変異だけで 36 体ずつ子を作った（構造変異と交叉は含まない）。

| 変異 | 泳者のままだった子 | 摂取量の中央値（親は 123） |
|---|---|---|
| 本番と同じ | 11 / 36 | 55 |
| 活性化関数の変化なし | 17 / 36 | 93 |
| 3 つの変異確率を 1/4 | 23 / 36 | 116 |

- その場で食べる最良個体（seed 300、第 13 世代、摂取量 220）の子でも、中央値は本番と同じ変異で 118、1/4 で 151 だった。

### 解釈と限界

- 泳ぎが得になる環境を用意しても、この選択と変異では泳ぎは定着しなかった。
- 泳者は自然に 1 度現れ、順位でも 1 位だったので、当時は、失われた主因を**変異が強く、良い性質が子に伝わりにくいこと**と考えた。
  下の比較で、これは一部だけ支持された。最良個体を残す仕組みがなく、親 8 体に子をほぼ均等に割り当てることも効いた可能性がある。
  どちらも進化実験としてはまだ検証していない。1 個体の子で測った結果である。
- 前の 2 スライスも同じ変異の強さなので、到達した摂取量が変異の強さで抑えられていた可能性がある。
- 「泳ぎは進化しない」とは言えない。40 世代、集団 24、6 seed での結果で、統計的有意性は主張しない。
- `outputs\` は Git 管理外なので、成果物は別の checkout にはない。

### 続き: 変異の確率だけを 1/4 にした比較

**状態:** 承認済み・完了（`outputs\swimming_niche_gentle_v1`、泳ぎの判定 `none_detected`、摂取量は `increased`）
**問い:** 同じ祖先・同じ環境で、変異の確率だけを 1/4 にすると、泳者が定着するか。

- 変えたのは重み 0.2 → 0.05、バイアス 0.2 → 0.05、活性化関数 0.08 → 0.02 の 3 つだけ（`niche_config(variant="gentle")`）。
  変異 1 回の大きさ、構造変異、交叉、親の選び方、環境、seed 300〜305 は同じ。
- 泳ぎの定着の基準は上と同じ。別に、最終世代の全 24 体の摂取量の中央値を同じ seed の前回と比べ、5 seed 以上で高ければ
  `increased`、5 seed 以上で低ければ `decreased`、それ以外は `unclear` とする。
- 各世代の摂取量 1 位の適格個体を、両方の実行で育て直して分類した（計 960 回）。

| seed | 摂取量の中央値（前回 → 1/4） | 最終世代の最大 | 子 / 親の摂取量の比（前回 → 1/4） | 泳者（1/4） |
|---|---|---|---|---|
| 300 | 97 → 164 | 192 | 0.73 → 0.84 | 0 |
| 301 | 81 → 130 | 217 | 0.81 → 0.79 | 0 |
| 302 | 89 → 128 | 141 | 0.81 → 0.89 | 0 |
| 303 | 76 → 118 | 161 | 0.79 → 0.85 | 0 |
| 304 | 84 → 141 | 182 | 0.82 → 0.83 | 0 |
| 305 | 109 → 135 | 178 | 0.79 → 0.81 | 0 |

- **摂取量は 6 seed すべてで増えた。最終世代の泳者は 0 体で、泳者が 1 位になった世代もなかった。**
- 1 位の測定は、前回の記録からは既知の `g5:i8` だけを泳者として見つけた。
- 子 1 体あたりの変化数は、重み 21.5 → 5.4、バイアス 3.4 → 0.8、活性化関数 1.4 → 0.4 だった。
- 比（子 / 親）は選ばれた親の偶然を含むので目安である。5 seed で上がったが、変化は小さい。
- 不適格は 5,760 評価中 113 件（`bond_limit` 112、`non_finite_state` 1）で、前回の 33 件より多い。
- 世代 0 の一致、設定の差、記録の照合、代表の再現を確認した。前回と今回で違う保存ソースは、変更した実験ファイル 2 本だけだった。

**事後の探索（判定には不使用、スクリプトは `outputs\swimming_niche_gentle_v1\posthoc`）**

- 各 seed の摂取量上位 20 体を育て直しても、泳者はいなかった。上位にいない泳者は、この方法では見つからない。
- 全世代で最も多く食べた個体は 145〜230 で、どれも 1036〜1885 区間で死滅した。`g5:i8` の 123 では勝てない。
- `g5:i8` は 2400 区間を過ぎると、2817 区間で物理失敗した。観察を延ばしても、そのままでは有利にならない。
- 分裂費用だけを 8 から 15 に上げると、`g5:i8` は 80、その場で食べる最良の 12 体の最大は 65、選択なしの 96 体の最大は 46 だった。
  20 では 38 / 42 / 34、30 では 38 / 26 / 29 で、摂取量全体が小さくなった。その場で食べる個体は費用 8 に適応したもので、
  費用 15 で進化した相手との比較ではない。

**解釈と限界**

- 変異を弱めると、選択はよく働いた。ただし集団が進んだ先は泳ぎではなく、「身体を伸ばしてその場で食べる」生き方だった。
- 前回の「変異の強さが主因」という見方は、**一部だけ支持された。** 摂取量の頭打ちには効いていたが、泳ぎが定着しない理由の
  全部ではない。泳ぎが弱いうちは、その場で食べる個体に負けるという谷が、残る主な障害とみられる。
- 泳者がこの条件でどれくらいの頻度で現れるかは分からない。6 seed の対応比較で、統計的有意性は主張しない。

### 続き: 分裂の費用だけを上げた比較

**状態:** 承認済み・完了（`outputs\swimming_niche_costly_v1`、泳ぎの判定 `none_detected`）
**問い:** 変異 1/4 のまま分裂の費用だけを 8 から 12 に上げ、身体を大きくする利点を減らすと、泳者が定着するか。

- 変えたのは分裂の費用だけ（`niche_config(variant="costly_growth")`）。ほかの条件、seed 300〜305、泳ぎの定着の基準は同じ。
- 分裂の費用が違うと食べられる量そのものが変わるので、摂取量の増減は判定しない。
- **費用 12 は、同じ seed の前回までの結果も見て選んだ。** `g5:i8` は 126、費用 8 で進化したその場で食べる 18 体の最大は 81、
  選択なしの 192 体の最大は 58 だった（10 では 122 / 126 / 83、15 では 80 / 65 / 49）。独立した確認ではない。
- 計画の独立レビューは、ユーザーの判断で省いた。

| seed | 最終世代: 泳者 / 動いて採る・その場型 | 1 位が動いて採る個体だった世代の数（泳者を含む） | 最終世代の最大摂取量 |
|---|---|---|---|
| 300 | 0 / 9 | 30 | 96 |
| 301 | 0 / 0 | 0 | 82 |
| 302 | 0 / 0 | 1 | 82 |
| 303 | 0 / 3 | 10（うち泳者 1） | 149 |
| 304 | 0 / 0 | 0 | 77 |
| 305 | 0 / 0 | 0 | 90 |

- **事前の基準では、泳ぎは定着しなかった。最終世代の泳者は 6 seed とも 0 体。**
- 一方、各世代の 1 位 240 体のうち、動いて採る個体（その場型と泳者の合計）は、費用 8 の 1 体から 41 体へ増えた。
  最終世代でも 0 体から 12 体になった。増えたのは 6 seed 中 2 seed（300 と 303）である。
- seed 303 では、第 32 世代の 1 位 `g32:i3` が泳者の基準を満たした。7 細胞の鎖で、2400 区間生き、摂取量 153 はこの条件での最大、
  600 区間以降の移動量は 6.0、減少率は 0.77 だった。後半の摂取量 96 は維持費 126 に届かず、自活はしていない。
- 最終世代の seed 303 の 24 体は、すべて `g32:i3` を先祖に持つ（交叉があるので、その遺伝子だけを受け継いだわけではない）。
  ただし、泳者の基準を満たす個体は残らず、摂取量の中央値は 65 のままだった。
- 不適格は 5,760 評価中 3 件（`bond_limit` 2、`non_finite_state` 1）で、前回の 113 件より大きく減った。
- 世代 0 の遺伝子型の一致、設定の差、記録の照合、代表の再現を確認した。1 位以外の探索（各 seed の上位 20 体と遠くへ進んだ個体、計 120 体）でも、
  泳者は `g32:i3` だけだった。

**解釈と限界**

- 身体を大きくする利点を減らすと、動きに頼って食べる個体が選ばれ、世代をまたいで続くようになった。
  同じ餌場の前の 2 回では、1 位にも最終世代にもほとんど見られなかった。環境分岐スライスの `slow` で進化した「その場型」と近い生き方である。
- それは泳ぎ続ける個体ではなく、少しずつ位置をずらしながら食べる個体が中心だった。
- 良い個体が出ても、集団全体には広がりにくい。seed 303 では、最大 149 に対し中央値は 65 だった。
  受け継ぎの弱さ、親への子の割り当て、世代数の不足のどれが効いているかは区別できていない。
- 環境は泳ぎに有利になるよう人が選んだ。費用も同じ seed の結果を見て選んだので、別の seed での確認が必要である。
- 6 seed の対応比較で、統計的有意性は主張しない。
