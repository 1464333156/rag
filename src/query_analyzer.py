"""Query 分析器：基于规则判断查询类型并计算 BM25 动态权重。"""

import re


class QueryAnalyzer:
    """基于规则的查询分析器，零 API 调用，毫秒级延迟。

    根据 query 的语言特征估算最优 BM25 权重，权重越高
    表示 query 越适合关键词检索，越低越适合向量语义检索。
    """

    def __init__(self, min_weight: float = 0.2, max_weight: float = 0.8):
        self.min_weight = min_weight
        self.max_weight = max_weight

        # 高频功能字（口语化语义 query 的特征）
        self._function_chars = set("的是在了有不我他这也和那与为所以因为可以应该")

    def analyze(self, query: str) -> float:
        """返回推荐的 BM25 权重，范围 [min_weight, max_weight]。

        >>> QueryAnalyzer().analyze("python里async和await怎么用")
        0.58
        """
        score = 0.0  # 从 0.5 基线开始

        length = len(query)

        # F1: query 长度
        if length < 8:
            score -= 0.15
        elif length >= 25:
            score += 0.10
            if length >= 40:
                score += 0.05

        # F2: 疑问/口语标记 → 偏语义型
        question_markers = ["怎么", "如何", "为什么", "是不是", "能不能",
                           "可以吗", "怎么样", "哪", "?", "？", "什么"]
        for marker in question_markers:
            if marker in query:
                score -= 0.08
                break

        # F3: 英文/技术词 → 区分度高，偏关键词型
        english_tokens = re.findall(r'[a-zA-Z]+', query)
        eng_bonus = min(len(english_tokens) * 0.03, 0.15)
        score += eng_bonus

        # F4: 数字 + 测量单位 → 精确检索
        digit_groups = re.findall(r'\d+', query)
        if digit_groups:
            unit_chars = set("倍克千克斤两小时分秒度米公里厘米毫米GBMBTBKb")
            has_unit = any(c in unit_chars for c in query)
            digit_bonus = min(len(digit_groups) * 0.03, 0.10)
            if has_unit:
                digit_bonus += 0.03
            score += digit_bonus

        # F5: 功能词密度 → 高密度 = 口语化语义型
        func_count = sum(1 for c in query if c in self._function_chars)
        func_density = func_count / length if length > 0 else 0
        if func_density > 0.3:
            score -= 0.12
        elif func_density < 0.1 and length > 6:
            score += 0.08

        weight = 0.5 + score
        return max(self.min_weight, min(self.max_weight, weight))

    def classify_query_type(self, query: str) -> str:
        """将 query 分为三类：keyword / semantic / mixed。"""
        w = self.analyze(query)
        if w >= 0.65:
            return "keyword"
        elif w <= 0.40:
            return "semantic"
        return "mixed"

    def is_transactional_query(self, query: str) -> bool:
        """Route query to MySQL when it asks about specific data/analytics.

        Returns True for: statistics, specific entities, data lookups.
        Returns False for: FAQ, policies, how-to, general knowledge.
        """
        q = query.lower()

        # ── FAQ/policy patterns (checked FIRST, takes priority) ──
        faq_patterns = [
            # Chinese FAQ
            r'(怎么|如何|怎样|咋).{0,3}(取消|修改|退|换|支付|付|操作|申请|投诉|联系)',
            r'(退货|退款|换货).{0,2}(政策|规则|流程|条件|需要)',
            r'(支持|接受|有哪些|什么).{0,3}(支付|付款|配送|快递)',
            r'(多长时间|多久|什么时候|几天).{0,4}(到|送|退|处理|回复)',
            r'(注册|登录|注销|找回).{0,2}(问题|账号|密码)',
            r'(怎么|如何).{0,2}(联系|找)',
            # English FAQ — procedural / how-to questions
            r'\bhow\b.{0,15}\b(cancel|refund|return|change|update|delete|create|contact|get|recover|reset|track|apply|check)\b',
            r'\bwhat\b.{0,15}\b(payment|delivery|shipping|refund|return)\b.{0,10}\b(method|policy|option|available|supported)\b',
            r'\bwho\s+are\s+you\b',
            r'\bwhat\s+(can|do)\s+you\s+(do|help|offer|provide)\b',
            r'\bhow\s+(long|much|many)\b.{0,15}\b(take|cost|time)\b',
        ]
        for pat in faq_patterns:
            if re.search(pat, q):
                return False

        # ── Transactional/analytics patterns → MySQL ──
        tx_patterns = [
            r'(多少|几个|数量|总数|总计|总共|共有).{0,2}(个|笔|条|位|订单|客户|商品|卖家)',
            r'(平均|最高|最低|最大|最小).{0,2}(价格|评分|金额|重量|体积)',
            r'(排名|排行|前\d|top\s*\d)',
            r'(统计|汇总|分布|占比|比例|趋势)',
            r'(本月|上月|今年|去年|\d{4}年|\d+月)',
            r'(各|每个|不同).{0,2}(类别|品类|类型|州|城市|状态|方式)',
            r'(订单|客户|支付|商品|卖家).{0,2}(状态|信息|详情|记录|列表|明细)',
            r'(哪个|什么).{0,2}(品类|类型|类别|城市|州|支付方式).{0,2}(最多|最少|最高|最低)',
            # English — must have quantitative/statistical context
            r'\bhow\s+many\b',
            r'\bhow\s+much\b',
            r'\b(count|total|average|sum|max|min|rank|top\s*\d)\b',
            r'\b(distribution|breakdown|statistics?|trend)\b',
            r'\b(most popular|least popular|highest|lowest)\b',
        ]
        for pat in tx_patterns:
            if re.search(pat, q):
                return True

        # ── Specific entity lookup (IDs, codes) → MySQL ──
        if re.search(r'[a-f0-9]{24,}', q):
            return True

        return False
