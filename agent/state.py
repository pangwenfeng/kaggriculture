"""Observation parsing: raw obs dict -> structured, defensive GameState.

Every accessor tolerates missing/malformed fields because a crash in the
validation episode marks the submission as Error.
"""


class GameState:
    """Parsed view of one turn's observation."""

    __slots__ = (
        "player", "day", "hour", "money", "tiles", "board_size",
        "farmer_pos", "hand_positions", "unlocked_quadrants", "hires_today",
        "prices", "inventory", "unlocked_shops",
        "shed", "seeds", "inventories", "opp_farm",
    )

    def __init__(self, obs):
        if not isinstance(obs, dict):
            obs = {}
        self.player = int(obs.get("player", 0) or 0)
        self.day = int(obs.get("day", 0) or 0)
        self.hour = int(obs.get("hour", 0) or 0)

        farms = obs.get("farms") or []
        farm = farms[self.player] if self.player < len(farms) else {}
        if not isinstance(farm, dict):
            farm = {}
        self.money = int(farm.get("money", 0) or 0)
        self.tiles = farm.get("tiles") or []
        self.board_size = len(self.tiles)
        pos = farm.get("farmer") or [4, 4]
        self.farmer_pos = (int(pos[0]), int(pos[1]))
        self.hand_positions = [
            (int(p[0]), int(p[1])) for p in (farm.get("hands") or [])
            if isinstance(p, (list, tuple)) and len(p) >= 2
        ]
        self.unlocked_quadrants = list(farm.get("unlocked_quadrants") or ["NW"])
        self.hires_today = int(farm.get("hires_today", 0) or 0)

        market = obs.get("market") or {}
        self.prices = dict(market.get("prices") or {})
        self.inventory = dict(market.get("inventory") or {})

        town = obs.get("town") or {}
        self.unlocked_shops = list(town.get("unlocked_shops") or [])

        private = obs.get("private") or {}
        self.shed = dict(private.get("shed") or {})
        self.seeds = dict(private.get("seeds") or {})
        self.inventories = [
            dict(inv) for inv in (private.get("inventories") or [])
            if isinstance(inv, dict)
        ]
        if not self.inventories:
            self.inventories = [{}]

        opp_id = 1 - self.player
        opp = farms[opp_id] if opp_id < len(farms) else {}
        self.opp_farm = opp if isinstance(opp, dict) else {}

    # -- tiles --------------------------------------------------------------
    def tile_at(self, x, y):
        """Return the tile at (x, y) or None if out of bounds."""
        if 0 <= y < self.board_size and 0 <= x < len(self.tiles[y]):
            return self.tiles[y][x]
        return None

    def iter_tiles(self):
        """Yield (x, y, tile) for every tile on the board."""
        for y in range(self.board_size):
            row = self.tiles[y]
            for x in range(len(row)):
                yield x, y, row[x]

    def is_unlocked(self, x, y):
        tile = self.tile_at(x, y)
        return tile != "LOCKED"

    # -- derived collections --------------------------------------------------
    def my_plants(self):
        """All PLANT tiles we own: list of (x, y, tile)."""
        out = []
        for x, y, tile in self.iter_tiles():
            if isinstance(tile, dict) and tile.get("kind") == "PLANT":
                out.append((x, y, tile))
        return out

    def my_animals(self):
        """All tiles holding an animal: list of (x, y, tile)."""
        out = []
        for x, y, tile in self.iter_tiles():
            if isinstance(tile, dict) and "animal" in tile:
                out.append((x, y, tile))
        return out

    def my_structures(self):
        """Empty COOP/PASTURE tiles: list of (x, y, tile)."""
        out = []
        for x, y, tile in self.iter_tiles():
            if isinstance(tile, dict) and tile.get("kind") in ("COOP", "PASTURE") \
                    and "animal" not in tile:
                out.append((x, y, tile))
        return out

    def empty_tiles(self):
        """Unlocked empty tiles: list of (x, y)."""
        return [(x, y) for x, y, t in self.iter_tiles() if t is None]

    def weeds(self):
        return [(x, y) for x, y, t in self.iter_tiles()
                if isinstance(t, dict) and t.get("kind") == "WEED"]

    def crop_counts(self):
        """Count of plants per crop type."""
        counts = {}
        for _, _, tile in self.my_plants():
            counts[tile["crop"]] = counts.get(tile["crop"], 0) + 1
        return counts

    # -- resources --------------------------------------------------------------
    def wheat_stock(self):
        """Total wheat available for feed (shed + all carried inventories)."""
        total = self.shed.get("WHEAT", 0)
        for inv in self.inventories:
            total += inv.get("WHEAT", 0)
        return total

    def fertilizer_stock(self):
        total = self.shed.get("FERTILIZER", 0)
        for inv in self.inventories:
            total += inv.get("FERTILIZER", 0)
        return total

    def carried_inventory_total(self, unit_index=0):
        """Number of items carried by unit (0 = farmer)."""
        if unit_index >= len(self.inventories):
            return 0
        return sum(v for v in self.inventories[unit_index].values() if v > 0)

    def shed_total(self):
        return sum(v for v in self.shed.values() if v > 0)


def parse(obs):
    """Entry point: raw observation -> GameState."""
    return GameState(obs)
