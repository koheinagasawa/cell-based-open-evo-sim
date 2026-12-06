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







