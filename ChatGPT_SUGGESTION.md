可以把 Kaggriculture 的获胜策略浓缩成以下几点：

1. **直接使用官方 Simulator**

   * 使用 `kaggle-environments` 提供的 Kaggriculture 环境。
   * 不需要自己重新实现游戏规则。
   * 官方 Simulator 就是离线搜索和策略训练的 Ground Truth。

2. **第一优先级：做大规模 Offline Simulation**

   * 不要一开始训练 RL。
   * 批量运行官方 Simulator。
   * 建立：

     * `state → action → next_state`
     * 最终资金
     * 胜负
     * 每日资产变化
     * 市场价格变化
   * 尽可能并行跑几十万～百万局。

3. **建立 Strategy Pool**

   * 先设计大量不同风格的策略：

     * Balanced
     * Crop-heavy
     * Animal-heavy
     * Melon Rush
     * Market-oriented
     * Aggressive Expansion
     * Defensive
   * 通过 Simulator 自动筛选。

4. **不要只优化最终现金**

   * Kaggriculture 本质是双人竞争。
   * 真正目标应该是：
     [
     \max P(Cash_{self}>Cash_{opponent})
     ]
   * 同时考虑最终现金差距和风险。

5. **核心是 Opponent Modeling**

   * 从对手公开状态判断其发展路线。
   * 例如：

     * 大量 Melon → 预测未来 Melon 供应暴增
     * 大量 Goose/Cow → 预测 Wheat 需求增加
     * 快速扩地 → 预测后期产能增加
   * 根据对手类型选择 counter strategy。

6. **重点研究动态市场**

   * 不要只看商品基础价格。
   * 重点预测：

     * 市场库存
     * Town 消耗
     * 自己未来产量
     * 对手未来产量
     * 未来价格
   * 核心决策变成：

     > **什么时候生产、什么时候持有、什么时候出售。**

7. **采用 Macro Strategy，而不是逐回合随机决策**

   * 例如：

     * Day 0–3：快速建立现金流
     * Day 4–10：建立动物/作物生产体系
     * Day 10–20：扩张产能
     * Day 20–30：控制市场并清算资产
   * 再由底层 Scheduler 将宏观计划转换成具体动作。

8. **使用 Beam Search / MCTS 做规划**

   * 当前状态生成多个候选策略。
   * 每个候选策略直接交给官方 Simulator rollout。
   * 比较未来收益/胜率。
   * 执行最优策略的一部分，然后重新规划。
   * 即：

     > **Receding Horizon Planning + Official Simulator**

9. **建立 Self-Play League**

   * 不要只和 Random Bot 测试。
   * 建立几十～几百个不同策略的 Bot。
   * 两两进行大量比赛。
   * 统计：

     * Win Rate
     * Elo
     * 对手克制关系
   * 找出：

     > 哪个策略克制哪个策略。

10. **做策略进化**

    * Top 策略保留。
    * 对策略参数进行 mutation / crossover。
    * 新策略继续进入 Simulator。
    * 形成：

      ```text
      Strategy
          ↓
      Simulator
          ↓
      Fitness
          ↓
      Selection
          ↓
      Mutation / Crossover
          ↓
      New Strategy
      ```
    * 这是非常适合 Kaggriculture 的路线。

11. **再考虑 RL，而不是一开始就 RL**

    * 先通过 Search / Evolution 找到高质量策略。
    * 生成大量 Expert Trajectory。
    * 再：

      ```text
      Search
        ↓
      Expert Data
        ↓
      Behavior Cloning
        ↓
      RL Fine-tuning
      ```
    * RL 用于学习和泛化，而不是从零探索整个游戏。

12. **最终可以训练 Value Model**

    * 学习：
      [
      V(s)=E[\text{最终收益}\mid s]
      ]
      或：
      [
      V(s)=P(\text{Win}\mid s)
      ]
    * 用 Value Model 加速 Beam Search / MCTS。

13. **利用 Farm Hand 做任务调度**

    * Farmer / Hand 本质上可以看作并行计算资源。
    * 优化：

      * 种植
      * 浇水
      * 收获
      * 喂养
      * 销售
      * 移动路径
    * 目标不是单纯增加 Hand，而是：
      [
      Marginal\ Profit > Marginal\ Cost
      ]

14. **最终 Agent 推荐采用三级架构**

    ```text
    Macro Strategy
          ↓
    Daily Planner
          ↓
    Turn Scheduler
          ↓
    Kaggriculture Action
    ```

15. **最推荐的完整技术路线**

    ```text
    官方 Kaggriculture Simulator
             ↓
    大规模并行 Simulation
             ↓
    Strategy Pool
             ↓
    Evolution / Search
             ↓
    Self-Play League
             ↓
    Opponent Modeling
             ↓
    Beam Search / MCTS
             ↓
    Value Model
             ↓
    RL Fine-tuning（可选）
             ↓
    Kaggle Submission
             ↓
    Kaggle 对局数据
             ↓
    策略迭代
    ```

16. **如果目标是冲榜，优先级我会这样排**

| 优先级 | 工作                 |  重要程度 |
| --- | ------------------ | ----: |
| 1   | 官方 Simulator 批量并行  | ⭐⭐⭐⭐⭐ |
| 2   | 策略搜索 / Evolution   | ⭐⭐⭐⭐⭐ |
| 3   | Self-Play League   | ⭐⭐⭐⭐⭐ |
| 4   | Opponent Modeling  | ⭐⭐⭐⭐⭐ |
| 5   | 动态市场预测             | ⭐⭐⭐⭐⭐ |
| 6   | Beam Search / MCTS |  ⭐⭐⭐⭐ |
| 7   | Value Model        |  ⭐⭐⭐⭐ |
| 8   | RL                 |   ⭐⭐⭐ |
| 9   | LLM Agent          |     ⭐ |
