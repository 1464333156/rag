"""下载 Bitext Customer Support 数据集并导入知识库。

Bitext 数据集（HuggingFace, CDLA-Sharing-1.0）：
  - 26,872 条客服 QA 对，覆盖 27 类 intent
  - 领域：订单 / 退款 / 付款 / 物流 / 账户 / 发票等
  - 来源：bitext/Bitext-customer-support-llm-chatbot-training-dataset

用法：
  python setup_bitext_corpus.py              # 全量导入（27 个文档）
  python setup_bitext_corpus.py --dry-run    # 预览，不入库
  python setup_bitext_corpus.py --split N    # 按 intent 拆分为 N 个子文档（默认 1）
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

from datasets import load_dataset
from tqdm import tqdm

from src.knowledge_base import KnowledgeBaseService

# ── 11 个类别 → 中文名映射 ──
CATEGORY_CN = {
    "ACCOUNT": "账户管理",
    "CANCELLATION_FEE": "取消费用",
    "CONTACT": "联系客服",
    "DELIVERY": "物流配送",
    "FEEDBACK": "投诉与评价",
    "INVOICE": "发票管理",
    "NEWSLETTER": "订阅管理",
    "ORDER": "订单管理",
    "PAYMENT": "支付问题",
    "REFUND": "退款处理",
    "SHIPPING_ADDRESS": "收货地址",
}

# ── 27 个 intent → 中文名映射 ──
INTENT_CN = {
    "create_account": "创建账户",
    "delete_account": "注销账户",
    "edit_account": "修改账户信息",
    "recover_password": "找回密码",
    "registration_problems": "注册问题",
    "switch_account": "切换账户",
    "check_cancellation_fee": "查询取消费用",
    "contact_customer_service": "联系客服",
    "contact_human_agent": "转人工客服",
    "delivery_options": "配送方式",
    "delivery_period": "配送时效",
    "complaint": "投诉",
    "review": "评价",
    "check_invoice": "查询发票",
    "get_invoice": "获取发票",
    "newsletter_subscription": "订阅资讯",
    "cancel_order": "取消订单",
    "change_order": "修改订单",
    "place_order": "下单",
    "track_order": "追踪订单",
    "check_payment_methods": "查询支付方式",
    "payment_issue": "支付异常",
    "check_refund_policy": "查询退款政策",
    "get_refund": "申请退款",
    "track_refund": "追踪退款进度",
    "change_shipping_address": "修改收货地址",
    "set_up_shipping_address": "设置收货地址",
}


def load_bitext_dataset(limit_per_intent: int = 0) -> list[dict]:
    """从 HuggingFace 加载 Bitext 数据集，合并所有 split 并返回记录列表。

    Args:
        limit_per_intent: 每个 intent 最多保留 N 条（0=全部）。用于快速测试。
    """
    # 优先使用国内镜像
    if not os.getenv("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

    print("正在从 HuggingFace 下载 Bitext 数据集...")
    ds = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")

    records = []
    for split in ds.keys():
        for row in tqdm(ds[split], desc=f"  加载 {split}"):
            records.append({
                "instruction": row["instruction"],
                "category": row["category"],
                "intent": row["intent"],
                "response": row["response"],
            })

    # 按 intent 限制数量，保持类别均衡
    if limit_per_intent > 0:
        counts: dict[str, int] = defaultdict(int)
        limited = []
        for r in records:
            if counts[r["intent"]] < limit_per_intent:
                limited.append(r)
                counts[r["intent"]] += 1
        records = limited

    print(f"共加载 {len(records)} 条 QA 对")
    return records


def deduplicate(records: list[dict]) -> list[dict]:
    """按 instruction 去重，保留首次出现的记录。"""
    seen = set()
    unique = []
    for r in records:
        key = r["instruction"].strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append(r)
    if len(unique) < len(records):
        print(f"去重：{len(records)} → {len(unique)} 条（移除 {len(records) - len(unique)} 条重复）")
    return unique


def build_document(intent: str, category: str, qa_pairs: list[dict]) -> str:
    """将同一 intent 的 QA 对构建为一个 Markdown 格式的文档。"""
    cn_intent = INTENT_CN.get(intent, intent)
    cn_category = CATEGORY_CN.get(category, category)

    lines = [
        f"# 电商客服FAQ — {cn_category} / {cn_intent}",
        f"",
        f"> 意图分类: {intent} | 所属类别: {category} | QA 对数量: {len(qa_pairs)}",
        f"",
        f"---",
        f"",
    ]

    for i, qa in enumerate(qa_pairs, 1):
        instruction = qa["instruction"].strip()
        response = qa["response"].strip()
        lines.append(f"## 问题 {i}")
        lines.append(f"")
        lines.append(f"**用户**: {instruction}")
        lines.append(f"")
        lines.append(f"**客服**: {response}")
        lines.append(f"")

    return "\n".join(lines)


def build_documents_by_intent(records: list[dict]) -> list[tuple[str, str, str]]:
    """按 intent 分组，返回 [(filename, content, intent), ...] 列表。"""
    grouped: dict[str, dict] = defaultdict(lambda: {"category": "", "pairs": []})

    for r in records:
        intent = r["intent"]
        grouped[intent]["category"] = r["category"]
        grouped[intent]["pairs"].append(r)

    documents = []
    for intent, data in sorted(grouped.items()):
        cn = INTENT_CN.get(intent, intent)
        filename = f"Bitext客服FAQ_{cn}.txt"
        content = build_document(intent, data["category"], data["pairs"])
        documents.append((filename, content, intent))

    return documents


def main():
    parser = argparse.ArgumentParser(description="导入 Bitext 客服数据集到知识库")
    parser.add_argument("--dry-run", action="store_true", help="预览模式，不入库")
    parser.add_argument("--split", type=int, default=1, metavar="N",
                        help="每个 intent 拆分为 N 个子文档（默认 1）")
    parser.add_argument("--intent", type=str, default=None, metavar="NAME",
                        help="仅导入指定 intent（如 get_refund），默认全部")
    parser.add_argument("--limit", type=int, default=0, metavar="N",
                        help="每个 intent 最多导入 N 条（0=全部），用于快速测试")
    args = parser.parse_args()

    from src import config
    config.setup()

    # 1. 清理旧 Bitext 数据的 md5 记录（可选）
    md5_path = "md5.text"
    if os.path.exists(md5_path) and not args.dry_run:
        print("提示: 如需清空旧数据重新导入，请先删除 md5.text 和 chroma_db/")
        print()

    # 2. 加载 & 去重
    records = load_bitext_dataset(limit_per_intent=args.limit)
    records = deduplicate(records)

    # 过滤单个 intent
    if args.intent:
        records = [r for r in records if r["intent"] == args.intent]
        if not records:
            print(f"未找到 intent: {args.intent}")
            valid = sorted(set(r["intent"] for r in load_bitext_dataset()))
            print(f"有效的 intent: {', '.join(valid)}")
            sys.exit(1)
        print(f"仅导入 intent={args.intent}，共 {len(records)} 条")

    # 3. 构建文档
    docs = build_documents_by_intent(records)
    print(f"\n共生成 {len(docs)} 个文档（按 intent 分组）")

    # 统计
    total_pairs = sum(1 for r in records)
    print(f"QA 对总数: {total_pairs}")
    print(f"Intent 数量: {len(docs)}")
    print()

    # 4. 预览
    for filename, content, intent in docs:
        cn = INTENT_CN.get(intent, intent)
        cat = CATEGORY_CN.get(next((r["category"] for r in records if r["intent"] == intent), ""), "")
        print(f"  {filename:<40} {cat:<12} {cn:<16} ({len(content)} 字符)")

    if args.dry_run:
        print(f"\n[Dry-run] 预览完成，共 {len(docs)} 个文档未实际导入。")
        return

    # 5. 导入
    print(f"\n开始导入知识库...")
    kb = KnowledgeBaseService()

    success = 0
    for filename, content, intent in docs:
        result = kb.upload_by_file(content.encode("utf-8"), filename)
        status = "[OK]" if "[Success]" in result else "[FAIL]"
        cn = INTENT_CN.get(intent, intent)
        print(f"  {status} {cn} — {result}")
        if "[Success]" in result:
            success += 1
        elif "[Repeat]" in result:
            success += 1  # 去重也算成功

    print(f"\n导入完成: {success}/{len(docs)} 个文档")

    # 6. 检查状态
    n = kb.vector_service.get_chunk_count()
    print(f"当前 Chroma 中共 {n} 个 chunks")


if __name__ == "__main__":
    main()
