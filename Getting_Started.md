# Kaggriculture: Getting Started

> 来源:[Kaggle Notebook — Kaggriculture: Getting Started](https://www.kaggle.com/code/bovard/kaggriculture-getting-started)
> 作者:Bovard Doerschuk-Tiberi(竞赛主办方)
>
> Farm your way to market dominance!玩家收获农产品和动物产品,在动态市场中出售。

---

## 1. 游戏机制速览

- **Farmer(农民)**:每回合执行一个动作;一个赛季共 30 天,每天 24 回合(共 720 回合)。
- **Crops and animals(作物与动物)**:各有自己的种子成本、首次产出时间和总收益。
- **Daily care(日常照料)**:植物每天必须浇水,否则变成杂草;动物必须喂食,否则会逃跑。
- **Market prices(市场价格)**:随供给波动;卖出某产品会压低其价格;不同作物受过剩冲击的跌幅不同。
- **Town shops(城镇商店)**:随赛季推进解锁,持续购买产品,逐步抬高价格。
- **Farm hands(雇工)**:可按天雇佣,当天每次雇佣费用递增。
- **Farm expansion(农场扩张)**:初始拥有一块象限土地,可加价购买其余三块。
- **Shed(仓库)**:存放收获物,上限 100 件,超出部分在每天结束时被丢弃。
- **Win condition(获胜条件)**:赛季结束时银行存款最多者获胜。

---

## 2. 环境安装与创建

### 2.1 安装依赖

```python
%%capture
!pip install --upgrade "kaggle-environments>=1.32.2"
```

### 2.2 创建环境并查看基本信息

```python
from kaggle_environments import make

env = make("kaggriculture", debug=True)
print(f"Environment: {env.name} v{env.version}")
print(f"Players: {env.specification.agents}")
print(f"Max steps: {env.configuration.episodeSteps}")
```

输出:

```
Environment: kaggriculture v0.1.0
Players: [2]
Max steps: 720
```

---

## 3. 理解观测(Observation)

每个回合你的智能体会收到一个 observation,包含:

### 3.1 顶层字段

- **player** — 你的玩家 id(0 或 1)。
- **day / hour** — 当前游戏内天数(0 起始)和当天回合数(0 起始;每天共有 `turnsPerDay` 个回合)。
- **farms** — 双方公开的农场状态列表,按玩家 id 索引。
- **market(共享)** — 每种产品(`WHEAT`、`CARROT`、`TOMATO`、`STRAWBERRY`、`MELON`、`EGG`、`MILK`、`WOOL`、`FERTILIZER`)的库存和当前价格。
- **town(共享)** — `unlocked_shops`,当前产生逐 tick 需求的商店列表。
- **private** — 你自己的隐藏状态(对手不可见)。

### 3.2 每个 farm 的字段

- **money** — 当前银行存款。
- **tiles** — `boardSize × boardSize` 网格,索引方式为 `tiles[y][x]`;每个格子为 `None`(空地)、`"LOCKED"`(未拥有的象限),或描述 PLANT / WEED / COOP / PASTURE 的 dict(见 3.4)。
- **farmer** — 主农民的 `[x, y]` 位置。
- **hands** — 当天已雇佣雇工的 `[x, y]` 位置列表。
- **unlocked_quadrants** — `["NW", "NE", "SW", "SE"]` 的子集。
- **hires_today** — 今天已雇佣次数(决定下一次 `HIRE` 的价格)。

### 3.3 private 字段

- **shed** — 仓库中每种产品和动物(`GOOSE`、`COW`、`SHEEP`)的数量。
- **seeds** — 每种作物的种子数量。
- **inventories** — 每个单位随身携带的库存;`[0]` 是主农民,`[1..]` 是当天雇工(按顺序)。

### 3.4 Tile dict 的几种形式

- **Plant(植物)**:`{kind: "PLANT", crop, planted_day, watered_today, consecutive_unwatered, yield_units, max_lifespan_step, fertilized_until_day}` — 当 `consecutive_unwatered >= 2` 时,当天结束时该格变为杂草。
- **Weed(杂草)**:`{kind: "WEED"}` — 必须先 `DIG` 才能再次使用该格。
- **Coop / Pasture(空禽舍/牧场)**:`{kind: "COOP" | "PASTURE"}`。
- **Coop / Pasture(已占用)**:额外包含 `animal, placed_day, yield_units, fed_today, consecutive_unfed, cared_today, fertilizer_available, pending_care_bonus`。`consecutive_unfed >= 2` 表示动物已逃跑。

### 3.5 智能体返回值

你的智能体返回一个动作 dict,包含农民、所有雇工和市场的动作:

```python
{"farmer": 'PASS', "hands": [], "market": []}
```

---

## 4. 跑一局看看观测长什么样

```python
# Run a quick game to see what the observation looks like
env = make("kaggriculture", debug=True)
env.run(["random", "random"])

# Peek at the initial observation
obs = env.steps[1][0].observation  # step 1 = first action step
items = obs.market.prices.keys()
print(f"Player: {obs.player}")
print(f"Player {obs.player}'s Unlocked Farm Areas: {obs.farms[obs.player].unlocked_quadrants}")
for i in items:
    print(f"{i} Price: {obs.market.prices[i]}")
```

输出:

```
Player: 0
Player 0's Unlocked Farm Areas: ['NW']
WHEAT Price: 26
CARROT Price: 36
TOMATO Price: 60
STRAWBERRY Price: 128
MELON Price: 256
EGG Price: 50
MILK Price: 169
WOOL Price: 206
FERTILIZER Price: 100
```

---

## 5. 第一个智能体:Melon Maxxer

策略思路很简单:

- 只要甜瓜种子用完且现金足够,就再买一颗种子。
- 走向最近的空格并种下甜瓜;如果已经站在甜瓜植株上,就浇水(长熟后收获)。
- 甜瓜在仓库堆积后,只有当市场价格高于阈值时才卖出,否则持有等待更好价格。
- 把收益重新投入买更多种子,循环往复。

这展示了游戏的核心要素:**读取观测、维护农场、观察市场**。

### 5.1 完整代码

```python
from kaggle_environments.envs.kaggriculture.kaggriculture import CROPS

MELON_SEED_COST = CROPS["MELON"]["seed"]
MELON_MAX_YIELD_DAY = CROPS["MELON"]["max_yield_day"]
SELL_THRESHOLD = 200

def _step_toward(fx, fy, tx, ty):
    if fx > tx:
        return "WEST"
    if fx < tx:
        return "EAST"
    if fy > ty:
        return "NORTH"
    if fy < ty:
        return "SOUTH"
    return None

def _find_target_tile(farm, board_size, have_seed):
    fx, fy = farm["farmer"]
    candidates = []
    for y in range(board_size):
        for x in range(board_size):
            tile = farm["tiles"][y][x]
            if isinstance(tile, dict) and tile.get("kind") == "PLANT" and tile["crop"] == "MELON":
                purpose = None
                # Harvest if ripe.
                age_ok = tile["yield_units"] > 0
                if age_ok and tile.get("planted_day") is not None:
                    purpose = "harvest"
                if not tile["watered_today"]:
                    purpose = "water" if purpose is None else purpose
                if purpose:
                    candidates.append((x, y, purpose))
            elif tile is None and have_seed:
                candidates.append((x, y, "plant"))

    if not candidates:
        return None

    priority = {"harvest": 0, "water": 1, "plant": 2}
    candidates.sort(key=lambda c: (priority[c[2]], abs(c[0] - fx) + abs(c[1] - fy)))
    return candidates[0]

def melon_maxxer(obs):
    farms = obs.get("farms", [])
    player = obs.get("player", 0)
    private = obs.get("private", {}) or {}
    if not farms or player >= len(farms):
        return {"farmer": ["PASS"], "hands": [], "market": []}

    farm = farms[player]
    board_size = len(farm["tiles"])
    fx, fy = farm["farmer"]
    tile = farm["tiles"][fy][fx]
    day = obs.get("day", 0)

    seeds = private.get("seeds", {})
    shed = private.get("shed", {})
    market_prices = (obs.get("market", {}) or {}).get("prices", {})
    melon_price = market_prices.get("MELON", 0)

    market = []

    # Sell melons only when the market is paying enough.
    melons_in_shed = shed.get("MELON", 0)
    if melons_in_shed > 0 and melon_price >= SELL_THRESHOLD:
        market.append(["SELL", "MELON", melons_in_shed])

    # Top up seed inventory so the next empty tile can be planted.
    if seeds.get("MELON", 0) == 0 and farm["money"] >= MELON_SEED_COST:
        market.append(["BUY_SEED", "MELON", 1])

    # Decide farmer action.
    farmer = ["PASS"]

    if isinstance(tile, dict) and tile.get("kind") == "PLANT" and tile["crop"] == "MELON":
        age = day - tile["planted_day"]
        if age >= MELON_MAX_YIELD_DAY and tile["yield_units"] > 0:
            farmer = ["HARVEST"]
        elif not tile["watered_today"]:
            farmer = ["WATER"]
        else:
            target = _find_target_tile(farm, board_size, seeds.get("MELON", 0) > 0)
            if target:
                step = _step_toward(fx, fy, target[0], target[1])
                if step:
                    farmer = [step]
    elif tile is None and seeds.get("MELON", 0) > 0:
        farmer = ["PLANT", "MELON"]
    else:
        target = _find_target_tile(farm, board_size, seeds.get("MELON", 0) > 0)
        if target:
            step = _step_toward(fx, fy, target[0], target[1])
            if step:
                farmer = [step]

    return {"farmer": farmer, "hands": [], "market": market}
```

### 5.2 关键设计点

| 要素 | 实现方式 |
|---|---|
| 常量来源 | 直接从环境包导入 `CROPS["MELON"]`,避免硬编码 |
| 出售时机 | `SELL_THRESHOLD = 200`:低于阈值囤货,高于阈值全卖(应对过剩跌价) |
| 种子补给 | 种子为 0 且现金足够时自动 `BUY_SEED`,保持连续种植 |
| 寻路 | `_step_toward` 每回合朝目标走一格(曼哈顿方向) |
| 目标选择 | `_find_target_tile` 收集候选格,按优先级 **harvest > water > plant**,同级按距离排序 |
| 成熟判定 | `age = day - planted_day`,达到 `max_yield_day` 且 `yield_units > 0` 时收获 |

---

## 6. 对局测试与回放

```python
# Test it against the random agent
env = make("kaggriculture", debug=True)
env.run([melon_maxxer, "random"])

final = env.steps[-1]
for i, s in enumerate(final):
    print(f"Player {i}: reward={s.reward}, status={s.status}")

env.render(mode="ipython", width=800, height=600)
```

输出:

```
Player 0: reward=6099.0, status=DONE
Player 1: reward=0.0, status=DONE
```

`env.render(mode="ipython")` 会生成可交互的对局回放画面(需在 Notebook 环境中查看)。

Melon Maxxer 对阵 random 基线以 **6099 金币** 完胜。

---

## 7. 要点总结

1. **观测驱动**:智能体的一切决策都基于每回合的 `obs` dict——公开状态(farms/market/town)+ 私有状态(private)。
2. **动作格式**:返回 `{"farmer": [...], "hands": [...], "market": [...]}`,农民每回合一个动作,市场指令可多条(上限 10)。
3. **市场是动态的**:自己卖出会压低价格,因此"持有待涨 + 阈值出售"比无脑抛售更优。
4. **本地测试闭环**:`make → run → 读 reward → render 回放`,这是迭代智能体的标准流程。
5. **提交要求**:根目录 `main.py` 定义 agent 函数,文件位于 `/kaggle_simulations/agent/`,包大小 ≤ 100 MiB。
