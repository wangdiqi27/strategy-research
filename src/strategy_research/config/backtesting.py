G_BACKTEST_SYMBOL_LIST: list[str] = [
    'MA505', 'MA509', 'MA601', 'MA605',
    'FG505', 'FG509', 'FG601', 'FG605',
    'lc2505', 'lc2509', 'lc2601', 'lc2605',
    'jd2505', 'jd2509', 'jd2601', 'jd2605',
    'ps2510', 'ps2512', 'ps2602', 'ps2604',
    'ag2501', 'ag2505', 'ag2601', 'ag2605',
    'AP505', 'AP512', 'AP605', 'AP612',
]

G_BACKTEST_PRODUCT_LIST: list[str] = [
    'FG',  # 玻璃
    # 'MA',  # 甲醇
    # 'SA',  # 纯碱
    # 'SH',  # 烧碱
    # 'UR',  # 尿素
    # 'SF',  # 硅铁
    # 'SM',  # 锰硅

    'lc',  # 碳酸锂
    'ps',  # 多晶硅
    # 'si',  # 工业硅

    'jm',  # 焦煤
    # 'l',   # 聚乙烯(塑料)
    # 'v',   # 聚氯乙烯(pvc)
    # 'pp',  # 聚丙烯
    # 'eb',  # 苯乙烯
    # 'i',   # 铁矿石
    # 'eg',  # 乙二醇

    'ag',  # 白银
    # 'rb',  # 螺纹
    # 'hc',  # 热卷
    # 'bu',  # 沥青
    # 'sp',  # 纸浆
    # 'ao',  # 氧化铝

    'sc',  # 原油
]

# OOS 样本外品种（overfit 检验域：从未参与任何版本迭代选型）
# 依据 README_oos_archive_2026-11-26.md：SH 缺合约数据绕过、au 因尾部判据未入选；
# 窗口与认证品种相同（2023-10 ~ 2026-07），合约缓存齐全。
# 报告落 factor-report/cross_trend/oos/<version>/<direction>/（CERT 落 cert/）。
G_OOS_BACKTEST_PRODUCT_LIST: list[str] = [
    'sn',  # 锡（+84% 上行）
    'cu',  # 铜（+55% 上行）
    'nr',  # 20号胶（+30% 上行）
    'zn',  # 锌（+16% 上行）
    'SA',  # 纯碱（-33% 下行）
]
