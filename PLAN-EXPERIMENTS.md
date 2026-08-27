# 启发式实验分支计划(分支 `m2-strategy-search`)

> 本分支**暂不使用 RL**(RL 交付保留在 `main` 分支作为参照基线)。
> 路线输入:`ChatGPT_SUGGESTION.md`;开发主轴沿用 `PLAN.md` 的 M2 起。
> 进度标记:[x] 完成 / [ ] 待办 / [~] 进行中。数据记录在 `results/`(gitignore)
> 与 `EXPERIENCE.md`。

## 指导思想(摘自建议文档,按优先级落地)

1. **官方 Simulator 是唯一 Ground Truth**:不自实现规则,所有筛选结论必须
   来自 `kaggle_environments` 真实对局。
2. **目标函数以胜率优先**:\(P(Cash_{self} > Cash_{opp})\) 为主指标,
   平均分差为辅,不只看最终现金。
3. **策略池 + 联赛筛选**:先设计多风格策略(单作物循环/瓜冲/扩张/动物
   /市场择时),用循环联赛自动淘汰。
4. **参数进化**:对关键阈值做变异/网格扫描(原计划 M6 的阈值扫描提前,
   作为常规筛选手段)。
5. **宏观分期策略**:Day 0–3 现金流 → Day 4–10 生产体系 → Day 10–20
   扩张 → Day 20–30 清仓,逐步替换"逐回合贪心"。
6. **RL 后置**:先用搜索/进化得到高质量策略,再考虑模仿学习微调
   (可选,回到 main 分支合并时评估)。

## 阶段

### E1 实验基础设施 [x]
- [x] `agent/strategies.py`:策略注册表,策略 = 无状态 `agent(obs)` 工厂
- [x] `scripts/experiments.py`:联赛 runner(全配对 × 双向 × N 局),
      输出 胜率 / Elo / 平均金币 / 平均分差,明细存 `results/league_*.csv`
- [x] 本分支 `main_dev.py` 置 `USE_RL=False`(启发式为唯一决策层)

### E2 策略池首版 [x]
- [x] 参数化单作物循环:`make_loop_agent(crop, sell_cap)`
- [x] 五个变体入池:`wheat_loop` / `carrot_loop` / `tomato_loop` /
      `strawberry_loop` / `melon_rush`
- [x] 内建对手可入池:`random` / `starter` / `pass`

### E3 联赛筛选 [x]
- [x] 小规模冒烟(约 4s/局)验证管线正确性
- [x] 完整池循环联赛(7 策略 × 每对 3 局):melon_rush **100% 胜 均 20711** >
      strawberry_loop 83% 11699 > tomato_loop 61% 5742 ≈ wheat_loop 56% 5762 >
      carrot_loop 33% 4683 > starter 17% 3530 > random。明细 `results/league_*.csv`

### M2 种植核心(原计划,以策略变体形式实现) [x]
- [x] `agent/planner.py`:作物评估(期望利润/地日 + 市场冲击惩罚),
      快慢作物配比约束(早期现金流);多作物轮作 → `value_crop_mix` 变体
- [x] 施肥策略:收益窗口 ≥2 天且上行收益 ≥ 2 倍肥价时施肥
      (官方语义:双倍日产量加成 3 天,仅浇水日生效)→ 合入 `value_crop_mix`
- [x] `agent/market.py`:分批出售 + 持有地板(0.85×基价)+ 末期清仓 +
      种子/肥料采购 → 与 planner 联动
- 验收(720 步 × 3 局):**对 wheat_loop 6/6 胜**(均 19841 vs 5674)、
      对 starter 6/6 胜、Elo 第 2(18579);距榜首 melon_rush 差 ~2200(配比约束代价)
- 踩坑:变体首版缺“到空地播种”分支致冻结 2669,见 EXPERIENCE 9

### M3 规模化(任务池 + 雇工 + 买地) [x]
- [x] `agent/tasks.py`:全局任务池与贪心分配(农民 + 雇工)
- [x] 雇工/买地决策 → `expansion` 变体入池(斐波那契雇工成本近乎免费;
      买地 1000/2000/4000,仅前 20 天买,保留金 800)
- 验收(720 步):对弱敌 20000-25000,但**联赛对 melon_rush 0/6**——
      重资产扩张与瓜冲正面对撞浅市场,价格崩溃不可逆;否定证据成立,
      选型不取 expansion(见 E5)

### M4 动物体系 [x]
- [x] `agent/animals.py`:鹅群全生命周期(免费建舍→BUY_ANIMAL 进棚→
      PICKUP→PLACE→每日 FEED/收肥/收蛋/CARE)+ 专职雇工 + 饲料缓冲购麦;
      关键机制:每只存活动物每日无条件产 1 肥,连饿 2 天逃跑,
      CARE+喂饱次日 +1 产;鹅净收益 ≈ 蛋50+肥100-饲25 = 125/天,
      约 3 天回本 → `animal_mix` 变体入池(私有名 `_an_` 前缀防打包遮蔽)
- 验收(60 局联赛):**animal_mix 100% 胜 24/24,均 26026**,正面击败
      melon_rush(收入不依赖瓜市,浅市场崩溃免疫);对 starter 均 ~28700

### M5 市场智能 [x]
- [x] 官方价格曲线精确复刻(`planner.model_price`,6471 次抽样 0 误差):
      库存低于 I0 上行、高于下行,形状函数含 hinge 增益 8;瓜市浅,
      超供 ~158 单位即崩到 $1 地板;另 $1 成交的销售不计入市场库存,
      末期地板价滴售零冲击成本(`market.sell_quantity` 利用)
- [x] 边际收益卖量:逐单位模拟卖后价格,边际价 < 0.85×基价即停,
      硬上限 8;末期 25/回合并随价格触底自动减量
- [x] 对手路线感知:`opp_crop_counts` 读对手田间株数,作物评分用收获期
      估价 `model_price(I0 + 双方田间株数 × 单产)`;对手暴露 ≥0.3T 时
      硬规避(分数 ×0.15)——建议文档 "Opponent Modeling" 的轻量落地

### E4 参数进化 [x]
- [x] 快慢作物配比扫描(0/0.2/0.35/0.5):0~0.2 最佳(~19.8k),
      0.35→18.8k、0.5→15.6k → `FAST_CROP_MIN_RATIO=0.2` 入 config
- [x] 规避阈值对照(5 格硬阈值对 mix 大胜但对 starter 崩到 10432)→
      折中取 0.3T 相对阈值
- [~] 保留 → 变异 → 再联赛的循环,记录谱系——搁置:animal_mix 已
      100% 胜率且动物经济接近饱和(2 鹅+1 雇工已吃满单农民动作预算),
      变异收益预期低;如线上遇强敌再启用

### E5 选型与交付 [x]
- [x] 最终联赛(60 局):melon_rush 95.8% 胜 均 19373;
      **value_crop_mix 79.2% 胜 均 20511(平均金币第一,最差 16300)**;
      expansion 50% 均 15460(最差 8100);wheat_loop 5802;starter 3530
- [x] 选型结论:`value_crop_mix`(平均金币第一且最差情形远优于
      expansion)→ 回迁 `main_dev.py`(`_m2_action`,降级链 RL→M2→骨架)
- [x] 打包:build_submission.py MODULES 增补 planner/market;打包版回归
      对 starter 5/5 胜(均 23207)、对 melon_rush 均 16340(该对局天然劣势,
      与开发版一致);修复扁平化命名冲突后提交(记入 `RESULT.md`)
- [x] M4 后选型更替:`animal_mix` 取代 value_crop_mix 回迁
      `main_dev.py`(`_m2_action` 加雇工动物手 + animal 市场流);
      MODULES 增补 animals.py;打包版回归对 starter 5/5 胜(均 29376)、
      对 melon_rush 3/3 胜(均 21835)→ 提交 V1.40

## 运行命令

```powershell
# 冒烟联赛(3 策略 × 每对 1 局)
python scripts/experiments.py --pool wheat_loop,melon_rush,random --games 1

# 全池循环联赛
python scripts/experiments.py --games 3

# 单策略对局(复用 M1 工具)
python scripts/run_local.py --opponent starter --games 3
```

## 与主线的关系

- 本分支产物(最优启发式)最终以打包提交形式合回 `main`;
- `main` 分支的 RL 交付(4504)作为对照基线:若启发式联赛榜首在
  720 步配对评估中显著超过它,则切换交付策略,否则两路线融合
  (专家轨迹克隆,建议文档第 11 条)。
