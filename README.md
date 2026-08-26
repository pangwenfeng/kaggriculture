# Kaggriculture Agent

针对 [Kaggle Kaggriculture 竞赛](https://www.kaggle.com/competitions/kaggriculture) 的自主农场经营 AI 智能体。竞赛形式:两个智能体各自经营虚拟农场,30 天赛季(720 回合)结束时**银行存款最多者获胜**。

本项目针对官方教程 `melon_maxxer` 的四个已知缺陷进行改进:

| 教程缺陷 | 本项目对策 | 状态 |
|---|---|---|
| 不雇工、不买地,困守单象限 | 容量驱动的雇工决策 + 分阶段购地 | 里程碑 3 |
| 只种瓜,错过其他高价作物 | 动态作物评估(地日利润 + 市场冲击惩罚) | 里程碑 2 |
| 从不施肥 | 购肥 + 动物产肥双来源,按收益窗口施肥 | 里程碑 2 |
| 一次性抛售砸穿价格 | 每回合限量分批出售 + 价格敏感度自适应 | 里程碑 2/5 |

## 项目结构

```
kaggriculture/
├── main.py                 # 提交产物:自包含 agent(obs)(竞赛要求位于顶层,勿手改)
├── main_dev.py             # 开发版主入口(打包源,由 build_submission 生成 main.py)
├── agent/                  # 策略模块(打包时内联进 main.py 提交)
│   ├── config.py           # 游戏常量 + 策略阈值(调优入口)
│   ├── state.py            # 观测解析(obs -> GameState,全字段防御)
│   ├── market.py           # 价格追踪/分批出售/买入决策(里程碑 2/5)
│   ├── planner.py          # 作物评估/施肥/雇工/买地(里程碑 2/3)
│   ├── animals.py          # 动物养殖与肥料内循环(里程碑 4)
│   ├── tasks.py            # 任务池 + 多单位调度(里程碑 3)
│   └── strategies.py       # 策略池注册表(联赛实验用,分支 m2-strategy-search)
├── rl/                     # 强化学习模块(里程碑 8)
│   ├── action_space.py     # 15 维 MultiDiscrete 宏动作布局
│   ├── features.py         # 观测 -> 68 维特征
│   ├── executor.py         # 宏动作 -> 原始动作展开(含自动买种/收割/补种)
│   ├── env_wrapper.py      # env.train() 的 Gymnasium 封装(奖励整形)
│   ├── heuristic_policy.py # 同管线启发式基线(小麦循环)
│   ├── policy_np.py        # 纯 numpy 推理(提交端使用)
│   ├── export.py           # SB3 检查点 -> 权重 JSON 导出
│   ├── rl_weights.json     # 当前交付权重(cur240,≈671 KiB)
│   ├── models/             # 交付模型目录(仅 cur240.zip,入 git,提交时引用)
│   └── checkpoints/        # 训练中间/备用检查点(gitignore,不上传 Kaggle)
├── scripts/
│   ├── run_local.py        # 本地对局评估
│   ├── train_rl.py         # PPO 课程训练(96→240→720,支持 --bc 热启动)
│   ├── eval_rl.py          # 模型评估,对比启发式基线
│   ├── experiments.py      # 联赛式策略筛选(分支 m2-strategy-search)
│   └── build_submission.py # 内联打包,输出顶层 main.py
├── PLAN.md                 # 里程碑计划与进度
├── PLAN-EXPERIMENTS.md     # 启发式实验分支计划(联赛筛选路线)
├── ChatGPT_SUGGESTION.md   # 策略路线建议(离线仿真/策略池/进化)
├── EXPERIENCE.md           # 实测数据与迭代优化日志
├── RESULT.md               # Kaggle 排行榜提交结果记录
├── Getting_Started.md      # 官方教程解析
├── README_OFFICAL.md       # 官方完整规则文档(机制/价格函数/回合处理顺序)
└── AGENTS_OFFICAL.md       # 官方智能体开发指南(观测/动作格式/提交流程)
```

## 环境准备

依赖安装在 `kaggle_env` conda 环境(Python ≥ 3.11):

```powershell
activate kaggle_env
# 安装依赖务必使用清华镜像:
pip install --upgrade "kaggle-environments>=1.32.2" -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> Windows 长路径问题:`kaggle-environments` 的深层依赖 `orbax-checkpoint`
> 会触发 260 字符路径限制,详见 EXPERIENCE.md 的解决方案(`--no-deps` 安装)。

## 参考文档

以下两份为竞赛主办方提供的官方说明文档，是机制判定的最终依据，
实现与调优时如有疑问优先查阅（本地 `config.py` 常量与实测结论需与其保持一致）：

| 文档 | 内容 | 重点章节 |
|---|---|---|
| `README_OFFICAL.md` | 完整游戏规则 | Object Types（作物/动物产量表）、Harvest Yields（浇水/施肥增产公式）、The Price Function（动态定价参数表）、Turn Processing Order（回合结算顺序） |
| `AGENTS_OFFICAL.md` | 智能体开发指南 | Observation Format（观测字段）、Action format（动作字典格式）、本地测试与提交方式 |

与实现直接相关的关键事实（摘自官方文档）：

- **种植当日计为第一个未浇水日**：新种子 `consecutive_unwatered = 1`，
  种植当天不浇水当夜即变杂草，无宽限期。
- **HARVEST 有日龄门槛**：需达到 `first_yield_day` 才有效，提前收获是静默无效动作。
- **棚屋不是地块**：不出现在 `tiles` 数组中；棚屋操作格为四个中心格
  `(4,4)/(5,4)/(4,5)/(5,5)`，即使所在象限未解锁也可执行 `PICKUP/DROP/PLACE`。
- **动物流程**：`BUY_ANIMAL` 进棚屋 → `PICKUP` 随身 → 站上对应空舍 `PLACE`；
  `CARE` 银行化增产奖励，下次产出日一次性兑现。
- **市场逐单位交替结算**：双方订单按单位交替报价成交，卖出按卖出前库存报价；
  高价品（草莓/瓜/奶/毛）`above_target > 1`，轻度过剩即跌穿 $1 地板。
- **城镇需求**：商店每 3 天有放回随机解锁（可重复，上限 8 实例），
  每实例每 4 回合消耗一份需求品；城镇中心每天消耗每种产品各 1。
- **LOCKED 地块可通行**：单位可穿越未购象限，但地块动作全部无效。
- **官方提供确定性种子**：`env.configuration["seed"]` 可用于复现对局。
- **`env.train()` 内置训练接口**：`trainer.step()` 返回 `(obs, 金币增量, done, info)`，
  专为 gym / stable-baselines 集成设计（本项目 `rl/` 模块即基于它）。

## 本地测试

```powershell
# 对 random 跑 3 局完整赛季(默认)
python scripts/run_local.py

# 对官方 starter 基线
python scripts/run_local.py --opponent starter --games 3

# 自对局(模拟官方 Validation Episode,必须零报错)
python scripts/run_local.py --opponent self
```

## 提交

```powershell
python scripts/build_submission.py          # 内联打包 -> 顶层 main.py(自包含,内嵌权重)
kaggle competitions submit kaggriculture -f main.py -m "..."
```

注意:顶层 `main.py` 是打包产物(勿手改);开发请改 `main_dev.py` + `agent/` + `rl/`,
改完重跑 `build_submission.py` 再生成。
提交要求:顶层含 `main.py` 且定义 `agent(obs)` 函数;包 ≤ 100 MiB;
运行时配额 6.5 GiB RAM / 1.6 vCPU;对局中禁止访问外部信息。

## 核心游戏机制速查

- 720 回合 = 30 天 × 24 回合;起始资金 $3000;每回合农民 1 个动作 + ≤10 条市场指令。
- 植物每天必须浇水(连续 2 天不浇变杂草);动物每天必须喂 1 小麦(连续 2 天不喂永久逃跑)。
- `FEED`/`FERTILIZE` 消耗执行单位**随身库存**,需先在棚屋 `PICKUP`;收获物进随身库存,
  棚屋旁 `DROP` 入仓(或每日结算自动入仓,容量 100,溢出丢弃)。
- 只有 `WHEAT` 和 `FERTILIZER` 可 `BUY_PRODUCT` 买回;市场价格随库存动态变动,卖出压价。
- 建鸡舍/牧场(`BUILD_COOP`/`BUILD_PASTURE`)**不花金币**;雇工成本为斐波那契数列
  (1,1,2,3,5,8…/天重置);土地按 $1k/$2k/$4k 顺序购买(NE→SW→SE)。
- 赛季结束库存不计分 → 末期必须清仓。
