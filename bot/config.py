from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class DeviceConfig:
    serial: str | None = None
    scrcpy_max_size: int = 1280
    scrcpy_bit_rate: int = 8_000_000
    frame_buffer_size: int = 10
    game_package: str = "com.supercell.clashofclans"  # 启动/重启游戏用的包名
    restart_on_start: bool = False   # 程序启动时游戏已在前台，是否先强制重启一次


@dataclass
class SafetyConfig:
    click_jitter_px: int = 15
    action_delay_range: tuple[float, float] = (0.3, 0.8)
    confirm_frames: int = 2
    max_attacks_per_session: tuple[int, int] = (8, 12)


# 各大本营等级的默认资源门槛：金币或圣水任一达标即进攻
DEFAULT_LOOT_BY_TH: dict[int, int] = {
    1: 500, 2: 1_000, 3: 2_000, 4: 12_000, 5: 18_000, 6: 46_000,
    7: 58_000, 8: 75_000, 9: 95_000, 10: 100_000, 11: 130_000,
    12: 165_000, 13: 200_000, 14: 240_000, 15: 280_000, 16: 320_000,
}


@dataclass
class AttackConfig:
    town_hall_level: int = 10
    min_loot_gold: int | None = None
    min_loot_elixir: int | None = None
    max_next_attempts: int = 20

    def _default_loot(self) -> int:
        return DEFAULT_LOOT_BY_TH.get(self.town_hall_level, 100_000)

    @property
    def gold_threshold(self) -> int:
        return self.min_loot_gold or self._default_loot()

    @property
    def elixir_threshold(self) -> int:
        return self.min_loot_elixir or self._default_loot()


@dataclass
class DeployConfig:
    card_slot_start: tuple[int, int] = (250, 518)
    card_slot_pitch: int = 81
    card_slot_count: int = 11
    spell_slot_start: int = 7    # 无英雄账号（低本）时法术起始槽的兜底（0-based）
    boundary_margin: int = 40
    max_rounds: int = 4
    map_bottom: int = 365
    max_recenter: int = 3
    spell_target_count: int = 6      # 每张法术卡的散点落点数量
    spell_inner_ratio: float = 0.6   # 落点从红区边界向基地中心收缩的比例（0~1）
    spell_inset: int = 26            # 在红区内部取落点时向内缩的像素，避开围墙外空地
    edge_mode: str = "random"        # 沿边下兵：random=随机挑相邻两条边，fixed=按 edge_pair
    edge_pair: list[str] = field(
        default_factory=lambda: ["left", "bottom"])  # 必须是相邻两条边
    edge_tolerance: int = 55         # 判定“点属于这条边”时离包围盒边界多远
    edge_inset: int = 18             # 边离画面边缘至少留这么多像素，否则滑动补边
    edge_swipe_step: int = 140       # 每次补边滑动的距离
    edge_max_swipes: int = 4         # 补边最多滑动几次


@dataclass
class UpgradeConfig:
    enabled: bool = False
    row_x: int = 1094            # 点击列表行的 x 坐标（行 y 由货币图标动态识别）
    cooldown: float = 20.0       # 两次升级尝试的最小间隔（秒）
    panel_timeout: float = 2.5   # 点“建造”后等待列表出现的时限
    confirm_timeout: float = 2.5  # 点列表行后等待确认框的时限
    max_failures: int = 3        # 连续失败次数上限，达到后本次会话不再升级
    nobuilder_cooldown: float = 600.0  # 工人全忙时暂停升级的时长（秒）
    storage_first: bool = True   # 建筑升级优先储金罐/圣水瓶（先把仓库容量顶上去）
    storage_scroll_times: int = 2  # 当前屏没认出仓库时最多下滑几次去找
    wall_dump_enabled: bool = True  # 切号进来资源已满且有闲余工人：把资源砸进城墙
    wall_dump_seconds: float = 240.0  # 城墙清资源流程的最长运行时间（秒）


@dataclass
class ClanWarConfig:
    enabled: bool = False
    attacks_per_session: int = 2   # 每个账号每轮最多打几场部落战
    scroll_max: int = 8            # 找不到推荐目标时最多扫描步数（含回顶部）
    map_prep_scrolls: int = 2      # 扫描前先把地图拖回顶部的次数
    scroll_interval: float = 1.0   # 两次滑动的最小间隔（秒）
    map_x: int = 640               # 战争地图滑动的 x（视频坐标）
    map_swipe_top: int = 160       # 滑动起点/终点 y
    map_swipe_bottom: int = 460
    back_interval: float = 1.0     # 返回主村庄时连续点返回键的间隔


@dataclass
class ClanWarLeagueConfig:
    """部落联赛（CWL）：每月一次，联赛期间每个账号每天打一场。

    实际流程：主村庄“部落”按钮 → 联赛弹窗“去查看” → 联赛战争地图
    （敌我双方基地在同一张地图上，没有“我军/敌军”切换）。
    顶部红字显示“准备日”时不能进攻，当天直接跳过。
    """

    enabled: bool = False
    attacks_per_day: int = 1     # 每个账号每天最多打几场联赛
    scroll_max: int = 8          # 上下扫描时最多滑几步
    scroll_interval: float = 1.0 # 两次滑动的最小间隔（秒）
    map_x: int = 640             # 上下拖动地图的手指 x（视频坐标）
    map_swipe_top: int = 160     # 手指终点 y（往上滑）
    map_swipe_bottom: int = 460  # 手指起点 y
    back_interval: float = 1.0   # 连续点“回营”的间隔


@dataclass
class WarStartConfig:
    """开部落战：上一场结束、能开新战时，用有开战权限（首领/副首领）的账号发起。

    能不能开看两个信号，任一命中就算能开：
      1. 主村庄左下角战争按钮显示“已结束”；
      2. 部落聊天里出现绿色“加入战争”。
    开战动作是：点“已结束”→ 战争结算页“发起战争！”→ 确认弹窗“发起战争！”。
    """

    enabled: bool = False
    accounts: list[str] = field(default_factory=list)  # 有开战权限的账号名，可多个，按顺序试
    interval_minutes: int = 60      # 两次检查开战的最小间隔（分钟）


@dataclass
class BattleEndConfig:
    sample_interval: float = 3.0
    stable_samples: int = 3
    stall_seconds: int = 25
    history_size: int = 10
    hero_ability_interval: float = 5.0    # 下完兵后每隔多久看一眼英雄技能
    hero_ability_saturation: float = 55.0  # 英雄卡平均饱和度低于它视为技能已用（变灰）
    hero_ability_uses: int = 3            # 每张英雄卡最多点几次（蛮王技能 3 次）


@dataclass
class AccountConfig:
    enabled: bool = False
    # 轮流使用的 Supercell ID 账号（按顺序），名称需与切换ID页显示一致
    names: list[str] = field(default_factory=list)
    attacks_per_account: int = 3   # 每个账号打完多少场后切下一个
    reward_taps: int = 5           # 切号加载页出现奖励宝箱时连续点击次数
    th_cache_hours: float = 168.0  # 大本营等级识别结果有效期（默认 7 天）
    loot_full_ratio: float = 0.95  # 资源条填充比例达到该值视为“资源已满”
    skip_valid_hours: float = 6.0  # “资源满且无可升级”状态的有效期，过期后重试该账号


@dataclass
class RedisConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 6379
    db: int = 0
    prefix: str = "coc"


@dataclass
class ScheduleConfig:
    enabled: bool = False
    interval_minutes: int = 90   # 启动点间隔：从 0 点起每 90 分钟一个启动点
    day_offset: bool = True      # 启动点再偏移“当天日期 % 10”分钟，错开整点


@dataclass
class MonitorConfig:
    enabled: bool = True
    hours: list[int] = field(default_factory=lambda: [6, 12, 18])  # 每天这几个时点后各截一次
    output_dir: str = "screenshots/monitor"   # 截图落盘目录（上传用的就是这张）


@dataclass
class EventRewardConfig:
    """限时活动“选择一项奖励”弹窗（战斗中弹出，必须点一张卡）。"""

    enabled: bool = True


@dataclass
class R2Config:
    """Cloudflare R2 上传凭证，单独放在 config/r2.yaml，不进 bot.yaml。"""

    enabled: bool = False
    endpoint: str = ""
    bucket: str = ""
    access_key: str = ""
    secret_key: str = ""
    public_base: str = ""


@dataclass
class EmailConfig:
    """QQ 邮箱告警配置，单独放在 config/email.yaml，不进 bot.yaml。"""

    enabled: bool = False
    smtp_host: str = "smtp.qq.com"
    smtp_port: int = 465             # QQ 邮箱 SSL 端口（587 则走 STARTTLS）
    username: str = ""               # 发件 QQ 邮箱（如 xxx@qq.com）
    auth_code: str = ""              # QQ 邮箱 SMTP 授权码（不是登录密码）
    sender: str = ""                 # 发件人显示名（默认同 username）
    recipients: list[str] = field(default_factory=list)  # 收件人邮箱列表
    subject_prefix: str = "[CoC助手] "
    cooldown: float = 600.0          # 两封告警邮件的最小间隔（秒），防刷屏


@dataclass
class Config:
    device: DeviceConfig = field(default_factory=DeviceConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    deploy: DeployConfig = field(default_factory=DeployConfig)
    clan_war: ClanWarConfig = field(default_factory=ClanWarConfig)
    league: ClanWarLeagueConfig = field(default_factory=ClanWarLeagueConfig)
    war_start: WarStartConfig = field(default_factory=WarStartConfig)
    battle_end: BattleEndConfig = field(default_factory=BattleEndConfig)
    upgrade: UpgradeConfig = field(default_factory=UpgradeConfig)
    accounts: AccountConfig = field(default_factory=AccountConfig)
    redis: RedisConfig = field(default_factory=RedisConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    event_reward: EventRewardConfig = field(default_factory=EventRewardConfig)
    r2: R2Config = field(default_factory=R2Config)
    email: EmailConfig = field(default_factory=EmailConfig)
    templates_dir: Path = Path("assets/templates")
    debug: bool = False          # debug 模式：DEBUG 日志 + 每帧画面存到 screenshots/debug/
    log_level: str = "INFO"


def load_r2_config(path: str | Path) -> R2Config:
    """读取独立的 R2 凭证文件；没有这个文件就当没配置，不影响主流程。"""
    p = Path(path)
    if not p.exists():
        return R2Config()
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return R2Config(**raw)


def load_email_config(path: str | Path) -> EmailConfig:
    """读取独立的邮箱告警配置；没有这个文件就当没配置，不影响主流程。"""
    p = Path(path)
    if not p.exists():
        return EmailConfig()
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return EmailConfig(**raw)


def load_config(path: str | Path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = Config()
    if d := raw.get("device"):
        cfg.device = DeviceConfig(**d)
    if s := raw.get("safety"):
        s["action_delay_range"] = tuple(s["action_delay_range"])
        s["max_attacks_per_session"] = tuple(s["max_attacks_per_session"])
        cfg.safety = SafetyConfig(**s)
    if a := raw.get("attack"):
        cfg.attack = AttackConfig(**a)
    if d := raw.get("deploy"):
        if "card_slot_start" in d:
            d["card_slot_start"] = tuple(d["card_slot_start"])
        cfg.deploy = DeployConfig(**d)
    if c := raw.get("clan_war"):
        cfg.clan_war = ClanWarConfig(**c)
    if l := raw.get("league"):
        cfg.league = ClanWarLeagueConfig(**l)
    if w := raw.get("war_start"):
        cfg.war_start = WarStartConfig(**w)
    if b := raw.get("battle_end"):
        cfg.battle_end = BattleEndConfig(**b)
    if u := raw.get("upgrade"):
        cfg.upgrade = UpgradeConfig(**u)
    if a := raw.get("accounts"):
        cfg.accounts = AccountConfig(**a)
    if r := raw.get("redis"):
        cfg.redis = RedisConfig(**r)
    if s := raw.get("schedule"):
        cfg.schedule = ScheduleConfig(**s)
    if m := raw.get("monitor"):
        cfg.monitor = MonitorConfig(**m)
    cfg.r2 = load_r2_config(Path(path).with_name("r2.yaml"))
    cfg.email = load_email_config(Path(path).with_name("email.yaml"))
    if p := raw.get("paths", {}).get("templates_dir"):
        cfg.templates_dir = Path(p)
    if l := raw.get("logging", {}).get("level"):
        cfg.log_level = l
    cfg.debug = str(raw.get("mode", "run")).lower() == "debug"
    return cfg
