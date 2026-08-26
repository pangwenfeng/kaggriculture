# Kaggriculture Agent 实施计划

> 进度标记:[x] 完成 / [ ] 待办 / [~] 进行中。验收数据记录在 EXPERIENCE.md。
> 分支 `m2-strategy-search` 另有 `PLAN-EXPERIMENTS.md`:暂关 RL,以官方
> Simulator 联赛筛选启发式策略,开发主轴仍从本计划 M2 开始。

## 目标

构建超越官方教程 `melon_maxxer`(单局 6099 金币)的竞赛级智能体,
修复其四个缺陷并加入动物肥料内循环,采用模块化结构、打包为单文件提交。

| 教程缺陷 | 对策 | 所属里程碑 |
|---|---|---|
| 不雇工不买地 | 容量驱动雇工 + 分阶段购地 | M3 |
| 只种瓜 | 地日利润作物评估 + 市场冲击惩罚 | M2 |
| 不施肥 | 购肥 + 动物产肥,收益窗口决策 | M2 |
| 一次性抛售 | 分批限量出售 + 价格敏感度自适应 | M2/M5 |

## 里程碑

### M1 骨架 [x]
- [x] 环境搭建:`kaggle_env` (Python 3.11) + kaggle-environments 1.32.7
- [x] `agent/config.py`:官方常量导入(含离线回退)+ 实测规则常量 + 策略阈值集中化
- [x] `agent/state.py`:obs -> GameState,全字段防御解析
- [x] `main.py`(根目录):入口 + 小麦循环骨架(含分批卖出雏形);策略模块位于 `agent/` 包
- [x] `scripts/run_local.py`:对局评估(支持 random/starter/pass/self)
- [x] 实测确认:建舍免费、雇工斐波那契成本、FEED/FERTILIZE 消耗随身库存
- 验收:对 random 3 局全胜(均 5882)、自对局零报错、胜 starter

### M2 种植核心 [ ]
- [ ] `agent/planner.py`:作物评估函数(期望利润/地日,市场冲击惩罚),多作物轮作
- [ ] 施肥策略:剩余收益窗口 >= 2 天且当日浇水时施肥;一次性作物窗口前半段优先
- [ ] `agent/market.py`:分批出售(每产品每回合 <= sell_cap),持有/出售阈值
- [ ] 主农民流程接入:播种作物由评估函数决定而非固定小麦
- 验收:单农民单象限收益显著超过 6099(教程基线)

### M3 规模化 [ ]
- [ ] `agent/tasks.py`:全局任务池(浇水>喂食>收获>收肥>种植>施肥>清杂草>建舍)
- [ ] 贪心分配:农民 + 雇工按曼哈顿距离认领,每单位每回合 1 动作
- [ ] 雇工决策:维护任务数超农民容量时按缺口 HIRE(成本斐波那契,设每日上限)
- [ ] 买地决策:现金 >= 地价 + 保留线且剩余赛季可回本(约 D5 NE / D10 SW)
- [ ] 随身库存管理:收获后顺路 DROP、喂食/施肥前 PICKUP
- 验收:对 starter 胜率 >= 80%

### M4 动物体系 [ ]
- [ ] `agent/animals.py`:建舍时机(免费动作)→ 放鹅 → 饲料闭环
- [ ] 小麦饲料缓冲:动物数 × FEED_BUFFER_DAYS,不足时市价补购
- [ ] 每日循环调度:FEED → CARE → HARVEST → COLLECT_FERTILIZER
- [ ] 肥料自产替代购肥,优先供给高价值作物
- 验收:多局无动物逃跑事故;肥料自给率 > 0

### M5 市场智能 [ ]
- [ ] 价格历史追踪(每回合记录 inventory/price),估计边际价格影响
- [ ] 自适应出售上限:根据敏感度收缩/放宽每回合出售量
- [ ] 城镇商店需求感知:解锁商店对应产品持有待涨
- [ ] 末期清仓:>= ENDGAME_DUMP_DAY 无条件全卖
- 验收:对比关闭市场智能的消融测试,金币提升

### M6 鲁棒化与调优 [ ]
- [ ] 杂草清理调度、异常动作防御、种子断供保护
- [ ] 阈值扫描:config.py 关键参数网格测试
- [ ] 对 starter 多局稳定性测试(>= 10 局)
- 验收:自对局与对基线均零异常;胜率稳定

### M7 打包提交 [x]
- [x] `scripts/build_submission.py`:按依赖序内联拼接(`main_dev.py` + `agent/` + `rl/`)→ **顶层 `main.py`**(竞赛要求位于顶层,自包含单文件 709 KiB,内嵌权重)
- [x] 打包产物回归:`run_local.py`(对 random 3W / starter 3W)+ build 自带 96 步验证局通过(2942,RL 加载成功)
- [x] 记录提交命令与版本说明:`kaggle competitions submit kaggriculture -f main.py -m "..."`

### M8 强化学习 [x]
- [x] `rl/` 模块:宏动作空间(15 维 MultiDiscrete)+ 68 维特征 + 宏动作执行器 + `env.train()` Gymnasium 封装
- [x] 启发式基线接入管线:96 步 ≈3041 / 720 步 ≈4699(对 random)
- [x] PPO 训练脚手架:`scripts/train_rl.py`(课程 96→240→720)+ `scripts/eval_rl.py`
- [x] 纯 numpy 推理:`rl/export.py` 导出权重(≈671 KiB JSON)→ `rl/policy_np.py`,与 torch 推理 719/719 全局长一致
- [x] `main.py` 接入 RL(USE_RL 开关,失败自动回退启发式骨架)
- [x] `scripts/build_submission.py` 内联打包 + 内嵌权重,回归通过(顶层 main.py,709 KiB,RL 加载成功)
- [x] 课程训练 + 复评:最终交付 `cur240.zip`,720 步 × 6 局均值 4504 > 启发式基线 4478(同种子配对)
  - 修复策略坍缩三件套:`dense_scale` 0.0005→0.005、`gamma` 0.99→0.999、行为克隆热启动(见 EXPERIENCE 坑 6)
  - 课程第三级 720 步续训反复净退化,逐评估后选 cur240 交付(见 EXPERIENCE 坑 7)
- [x] 最终权重导出 `rl/rl_weights.json` + 重新打包,对 random 3W / starter 3W
- [ ] 遗留:绝对值 ≈4500 仍低于 M1(5882),差距在执行器保守项(卖出上限/雇工/买地/施肥),留待 M2/M3

## 关键设计约束(贯穿所有里程碑)

1. `agent(obs)` 永不抛异常(外层兜底返回 PASS)。
2. 所有常量集中在 `config.py`,禁止散落魔法数字。
3. 市场指令每回合 <= 10 条;农民每回合 1 动作。
4. 模块间只通过 GameState + 返回的指令列表通信,便于打包拼接。
