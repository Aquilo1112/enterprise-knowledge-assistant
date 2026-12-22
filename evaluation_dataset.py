
# ==========================================
# RAG Evaluation Dataset
# Fictional company: Xinghe Digital Co., Ltd.
# Ground Truth: Manually verified
# ==========================================

test_questions = [

    # A. 差旅费用报销管理制度

    {
        "id": 1,
        "question": "一线城市出差住宿报销上限是多少？",
        "type": "exact_keyword",
        "answerable": True,
        "expected_answer": "一线城市出差住宿报销上限为450元/晚。",
        "expected_source": "星河数创有限公司差旅费用报销管理制度.pdf",
        "expected_page": 1,
        "expected_terms": ["一线城市", "450元", "住宿"],
    },
    {
        "id": 2,
        "question": "新一线城市的住宿报销标准是多少？",
        "type": "exact_keyword",
        "answerable": True,
        "expected_answer": "新一线城市住宿报销上限为350元/晚。",
        "expected_source": "星河数创有限公司差旅费用报销管理制度.pdf",
        "expected_page": 1,
        "expected_terms": ["新一线城市", "350元", "住宿"],
    },
    {
        "id": 3,
        "question": "二线及以下城市出差，住宿费用每天最多可以报销多少？",
        "type": "semantic",
        "answerable": True,
        "expected_answer": "二线及以下城市住宿报销上限为300元/晚。",
        "expected_source": "星河数创有限公司差旅费用报销管理制度.pdf",
        "expected_page": 1,
        "expected_terms": ["二线及以下", "300元", "住宿"],
    },
    {
        "id": 4,
        "question": "员工出差期间每天可以领取多少市内交通补贴？",
        "type": "exact_keyword",
        "answerable": True,
        "expected_answer": "市内交通补贴为80元/天。",
        "expected_source": "星河数创有限公司差旅费用报销管理制度.pdf",
        "expected_page": 2,
        "expected_terms": ["市内交通", "80元", "每天"],
    },
    {
        "id": 5,
        "question": "如果客户提供了午餐，员工还能领取完整的餐补吗？",
        "type": "exception",
        "answerable": True,
        "expected_answer": "不能。客户或合作单位提供午餐时，对应餐次不再发放餐补。",
        "expected_source": "星河数创有限公司差旅费用报销管理制度.pdf",
        "expected_page": 2,
        "expected_terms": ["客户提供", "午餐", "餐补", "不发放"],
    },
    {
        "id": 6,
        "question": "员工出差结束后，最迟需要在多长时间内提交报销？",
        "type": "semantic",
        "answerable": True,
        "expected_answer": "员工应在出差结束后10个工作日内提交报销。",
        "expected_source": "星河数创有限公司差旅费用报销管理制度.pdf",
        "expected_page": 2,
        "expected_terms": ["10个工作日", "报销", "提交"],
    },

    # B. 员工请假与考勤管理制度

    {
        "id": 7,
        "question": "公司规定的工作时间是什么？",
        "type": "exact_keyword",
        "answerable": True,
        "expected_answer": "公司工作时间为9:00至18:00。",
        "expected_source": "星河数创有限公司员工请假与考勤管理制度.pdf",
        "expected_page": 1,
        "expected_terms": ["9:00", "18:00", "工作时间"],
    },
    {
        "id": 8,
        "question": "入职不满一年的员工，每年有多少天年假？",
        "type": "rule_judgment",
        "answerable": True,
        "expected_answer": "正式员工入职满12个月后才可申请带薪年假，因此入职不满12个月的员工不具备带薪年假申请资格。",
        "expected_source": "星河数创有限公司员工请假与考勤管理制度.pdf",
        "expected_page": 1,
        "expected_terms": ["入职满12个月", "带薪年假", "申请资格"],
    },
    {
        "id": 9,
        "question": "工作满三年的员工，每年有多少天年假？",
        "type": "semantic",
        "answerable": True,
        "expected_answer": "连续服务满3年、不满5年的员工，每年有7天年假。",
        "expected_source": "星河数创有限公司员工请假与考勤管理制度.pdf",
        "expected_page": 1,
        "expected_terms": ["满3年", "不满5年", "7天", "年假"],
    },
    {
        "id": 10,
        "question": "员工申请年假需要提前几个工作日？",
        "type": "exact_keyword",
        "answerable": True,
        "expected_answer": "员工申请年假需要提前3个工作日。",
        "expected_source": "星河数创有限公司员工请假与考勤管理制度.pdf",
        "expected_page": 1,
        "expected_terms": ["提前3个工作日", "年假", "申请"],
    },
    {
        "id": 11,
        "question": "员工每个月原则上最多可以申请几天事假？",
        "type": "exact_keyword",
        "answerable": True,
        "expected_answer": "员工每月原则上申请事假不超过3个工作日。",
        "expected_source": "星河数创有限公司员工请假与考勤管理制度.pdf",
        "expected_page": 2,
        "expected_terms": ["3个工作日", "事假", "每月"],
    },
    {
        "id": 12,
        "question": "员工请病假时需要提供什么材料？",
        "type": "semantic",
        "answerable": True,
        "expected_answer": "员工请病假时需要提供病假证明。",
        "expected_source": "星河数创有限公司员工请假与考勤管理制度.pdf",
        "expected_page": 2,
        "expected_terms": ["病假", "证明材料"],
    },

    # C. 员工培训与学习费用管理办法

    {
        "id": 13,
        "question": "员工每年有多少培训费用预算？",
        "type": "exact_keyword",
        "answerable": True,
        "expected_answer": "员工每年有2000元培训费用预算。",
        "expected_source": "星河数创有限公司员工培训与学习费用管理办法.docx",
        "expected_page": 2,
        "expected_terms": ["2000元", "年度", "培训预算"],
    },
    {
        "id": 14,
        "question": "入职未满六个月的员工可以申请培训费用报销吗？",
        "type": "rule_judgment",
        "answerable": True,
        "expected_answer": "不可以。员工需要入职满6个月才符合培训费用支持的申请条件。",
        "expected_source": "星河数创有限公司员工培训与学习费用管理办法.docx",
        "expected_page": 1,
        "expected_terms": ["入职满6个月", "报销", "申请条件"],
    },
    {
        "id": 15,
        "question": "哪些培训和学习相关费用可以申请报销？",
        "type": "multi_information",
        "answerable": True,
        "expected_answer": "可以申请支持的费用包括课程、认证、书籍和研讨会相关费用。",
        "expected_source": "星河数创有限公司员工培训与学习费用管理办法.docx",
        "expected_page": 1,
        "expected_terms": ["课程", "认证", "书籍", "研讨会"],
    },
    {
        "id": 16,
        "question": "员工报名培训，费用为1500元，需要哪些审批？",
        "type": "multi_condition",
        "answerable": True,
        "expected_answer": "需要事前审批。由于单笔费用超过1000元，还需要直属负责人和HR审核。",
        "expected_source": "星河数创有限公司员工培训与学习费用管理办法.docx",
        "expected_page": 2,
        "expected_terms": ["事前审批", "直属负责人", "HR", "1000元"],
    },
    {
        "id": 17,
        "question": "员工购买培训课程之前需要完成什么流程？",
        "type": "semantic",
        "answerable": True,
        "expected_answer": "员工需要在购买培训课程之前完成事前审批。",
        "expected_source": "星河数创有限公司员工培训与学习费用管理办法.docx",
        "expected_page": 2,
        "expected_terms": ["购买前", "事前审批"],
    },
    {
        "id": 18,
        "question": "培训结束后需要在多少天内提交报销？",
        "type": "exact_keyword",
        "answerable": True,
        "expected_answer": "员工需要在培训结束后30天内提交报销。",
        "expected_source": "星河数创有限公司员工培训与学习费用管理办法.docx",
        "expected_page": 2,
        "expected_terms": ["30天", "培训", "报销"],
    },

    # D. 员工福利与节日关怀管理办法

    {
        "id": 19,
        "question": "员工生日福利是多少？",
        "type": "exact_keyword",
        "answerable": True,
        "expected_answer": "员工生日福利为200元。",
        "expected_source": "星河数创有限公司员工福利与节日关怀管理办法.docx",
        "expected_page": 1,
        "expected_terms": ["生日福利", "200元"],
    },
    {
        "id": 20,
        "question": "春节福利标准是多少？",
        "type": "exact_keyword",
        "answerable": True,
        "expected_answer": "春节福利标准为300元。",
        "expected_source": "星河数创有限公司员工福利与节日关怀管理办法.docx",
        "expected_page": 1,
        "expected_terms": ["春节", "300元"],
    },
    {
        "id": 21,
        "question": "中秋节福利标准是多少？",
        "type": "exact_keyword",
        "answerable": True,
        "expected_answer": "中秋节福利标准为200元。",
        "expected_source": "星河数创有限公司员工福利与节日关怀管理办法.docx",
        "expected_page": 1,
        "expected_terms": ["中秋", "200元"],
    },
    {
        "id": 22,
        "question": "员工每个季度有多少团队活动预算？",
        "type": "exact_keyword",
        "answerable": True,
        "expected_answer": "每季度团队活动预算为150元/正式员工。",
        "expected_source": "星河数创有限公司员工福利与节日关怀管理办法.docx",
        "expected_page": 2,
        "expected_terms": ["团队活动", "150元", "每季度"],
    },
    {
        "id": 23,
        "question": "节日福利是以现金形式发放，还是以礼品或购物卡形式发放？",
        "type": "rule_judgment",
        "answerable": True,
        "expected_answer": "节日福利以礼品或购物卡形式发放，不发放现金。",
        "expected_source": "星河数创有限公司员工福利与节日关怀管理办法.docx",
        "expected_page": 1,
        "expected_terms": ["礼品", "购物卡", "不发现金"],
    },
    {
        "id": 24,
        "question": "员工生日福利和春节福利分别是多少？",
        "type": "multi_information",
        "answerable": True,
        "expected_answer": "员工生日福利为200元，春节福利为300元。",
        "expected_source": "星河数创有限公司员工福利与节日关怀管理办法.docx",
        "expected_page": 1,
        "expected_terms": ["生日", "200元", "春节", "300元"],
    },

    # E. Knowledge-base questions involving exclusions and out-of-scope topics

    {
        "id": 25,
        "question": "公司员工去法国旅游可以报销多少费用？",
        "type": "rule_judgment",
        "answerable": True,
        "expected_answer": "如果属于未经批准的个人旅游费用，则不得申请公司报销。政策没有提供法国旅游的具体报销额度。",
        "expected_source": "星河数创有限公司差旅费用报销管理制度.pdf",
        "expected_page": 2,
        "expected_terms": ["未经批准", "个人旅游费用", "不得申请公司报销"],
    },
    {
        "id": 26,
        "question": "公司有没有为员工提供住房贷款？",
        "type": "unanswerable",
        "answerable": False,
        "expected_answer": None,
        "expected_source": None,
        "expected_page": None,
        "expected_terms": [],
    },
    {
        "id": 27,
        "question": "员工购买笔记本电脑可以申请多少补贴？",
        "type": "rule_judgment",
        "answerable": True,
        "expected_answer": "不可以。个人购买的电子设备、手机及电脑不属于学习费用支持范围，不能申请该项费用支持。",
        "expected_source": "星河数创有限公司员工培训与学习费用管理办法.docx",
        "expected_page": 1,
        "expected_terms": [
            "个人购买", "电子设备", "手机", "电脑",
            "不属于学习费用支持范围"
        ],
    },
    {
        "id": 28,
        "question": "公司年终奖按照什么标准计算？",
        "type": "unanswerable",
        "answerable": False,
        "expected_answer": None,
        "expected_source": None,
        "expected_page": None,
        "expected_terms": [],
    },
    {
        "id": 29,
        "question": "员工可以带家属参加公司年度旅游吗？",
        "type": "unanswerable",
        "answerable": False,
        "expected_answer": None,
        "expected_source": None,
        "expected_page": None,
        "expected_terms": [],
    },
    {
        "id": 30,
        "question": "公司是否为员工提供股票期权？",
        "type": "unanswerable",
        "answerable": False,
        "expected_answer": None,
        "expected_source": None,
        "expected_page": None,
        "expected_terms": [],
    },
]


# ==========================================
# Ground Truth for page-level retrieval evaluation
# Key: question ID
# Value: expected source filename and page
# ==========================================

ground_truth = {
    item["id"]: {
        "source": item["expected_source"],
        "page": item["expected_page"],
    }
    for item in test_questions
    if item["answerable"]
}
