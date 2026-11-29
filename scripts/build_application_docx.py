"""Generate the 大创 application content package for 鉴微知著.

Layout mirrors the 2025 VQA application: 仿宋_GB2312 headings, 五号 body,
22 pt fixed leading, 2-character first-line indent, Table Grid tables.
"""

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor

BODY_FONT = "宋体"
HEAD_FONT = "仿宋_GB2312"
MONO_FONT = "Consolas"

TITLE = (
    "鉴微知著——融合频域伪影分割与多模态取证智能体（Forensic-Agent）"
    "的 AIGC 音视频真伪溯源平台"
)


def set_run_font(run, name, size, bold=False, italic=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def heading(doc, text, level=1):
    para = doc.add_paragraph()
    para.paragraph_format.space_before = Pt(9 if level == 1 else 6)
    para.paragraph_format.space_after = Pt(4)
    para.paragraph_format.line_spacing = 1.3
    run = para.add_run(text)
    set_run_font(run, HEAD_FONT, 14 if level == 1 else 12, bold=True)
    return para


def body(doc, text, indent=True, bold_prefix=None, space_after=0):
    para = doc.add_paragraph()
    fmt = para.paragraph_format
    fmt.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    fmt.line_spacing = Pt(22)
    fmt.space_after = Pt(space_after)
    if indent:
        fmt.first_line_indent = Pt(21)
    if bold_prefix:
        run = para.add_run(bold_prefix)
        set_run_font(run, BODY_FONT, 10.5, bold=True)
    run = para.add_run(text)
    set_run_font(run, BODY_FONT, 10.5)
    return para


def bullet(doc, text, bold_prefix=None):
    para = doc.add_paragraph()
    fmt = para.paragraph_format
    fmt.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    fmt.line_spacing = Pt(22)
    fmt.left_indent = Pt(21)
    fmt.first_line_indent = Pt(0)
    if bold_prefix:
        run = para.add_run(bold_prefix)
        set_run_font(run, BODY_FONT, 10.5, bold=True)
    run = para.add_run(text)
    set_run_font(run, BODY_FONT, 10.5)
    return para


def formula(doc, text, tag=""):
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_before = Pt(3)
    para.paragraph_format.space_after = Pt(3)
    run = para.add_run(text + (f"    {tag}" if tag else ""))
    set_run_font(run, MONO_FONT, 10.5)
    run.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    return para


def caption(doc, text):
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_after = Pt(4)
    run = para.add_run(text)
    set_run_font(run, BODY_FONT, 9, italic=True)
    return para


def table(doc, headers, rows, widths=None):
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    head_cells = tbl.rows[0].cells
    for index, text in enumerate(headers):
        head_cells[index].text = ""
        para = head_cells[index].paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run(text)
        set_run_font(run, BODY_FONT, 9.5, bold=True)
    for row in rows:
        cells = tbl.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = ""
            para = cells[index].paragraphs[0]
            para.paragraph_format.line_spacing = Pt(15)
            run = para.add_run(str(value))
            set_run_font(run, BODY_FONT, 9.5)
    if widths:
        for row in tbl.rows:
            for index, width in enumerate(widths):
                row.cells[index].width = Pt(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return tbl


def build(path: str) -> None:
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)

    section = doc.sections[0]
    section.left_margin = Pt(90)
    section.right_margin = Pt(90)
    section.top_margin = Pt(72)
    section.bottom_margin = Pt(72)

    # ---------------------------------------------------------------- cover
    def cover_line(text, size=12, bold=False, spacing=Pt(10)):
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_after = spacing
        run = para.add_run(text)
        set_run_font(run, BODY_FONT, size, bold=bold)

    cover_line("大学生创新训练计划", 22, True, Pt(4))
    cover_line("创新类项目申报书 · 撰写提纲与内容底稿", 16, True, Pt(20))
    cover_line("项目名称：", 12, True, Pt(2))
    cover_line(TITLE, 13, True, Pt(8))
    cover_line("（本文件为各章节内容底稿，供团队分工扩写；封面信息与表格按学院模板填写）",
               10.5, False, Pt(28))
    cover_line("四川大学 · 计算机学院（软件学院、智能科学与技术学院）", 11, False, Pt(4))
    cover_line("2026 年 11 月", 11, False, Pt(24))

    doc.add_page_break()

    # ------------------------------------------------------------- 0. 导读
    heading(doc, "撰写说明", 1)
    body(
        doc,
        "本文件把项目的前期基础、研究内容与建设目标整理成申报书所需的完整论证材料：摘要、创新点、"
        "立项依据、关键科学问题、研究内容与总体框架、重点难点、研究方案与技术路线、实验设计与可行性、"
        "预期成果、参考文献，以及分工与统稿口径。全篇按“前期基础—研究内容—建设目标”三段式组织，"
        "同一项能力在各章节中的完成度表述保持一致。",
    )
    bullet(doc, "性能数字均标注数据集、判定带与误报约束，不单独给出裸指标。", "① ")
    bullet(doc, "术语统一使用功能名（如“图像篡改定位”“频域伪影分割”），模型代号仅在技术路线的括号中说明。", "② ")
    bullet(doc, "论述重点放在条件化推理与可复核性，即“可信优先”的技术定位。", "③ ")

    # ------------------------------------------------------------- 1. 摘要
    heading(doc, "一、项目摘要（限 200 字以内）", 1)
    body(
        doc,
        "频域伪影是区分真实采集与生成内容的关键线索，但现有工具只给单一分数，既不说输入被压缩到什么"
        "程度，也不说结论还剩多少可信度。本项目构建“鉴微知著”平台：以频域伪影分割网络为核心，联合"
        "像素级定位、噪声残差与音视频反欺骗多链路取证，提出质量条件化证据收缩与敏感度感知判定带，"
        "把输入质量建模进结论；以作用域隔离与互证门槛抑制武断结论；并以完整性清单支撑内容溯源与结论复算。",
    )

    heading(doc, "二、特色创新点（限 100 字以内，建议 2–3 点）", 1)
    bullet(doc, "频域伪影分割网络：融合谱能量与局部伪影，实现生成痕迹像素级定位。", "1. ")
    bullet(doc, "质量条件化证据收缩：按压缩强度缩放证据，结论随输入质量降级。", "2. ")
    bullet(doc, "作用域隔离与互证门槛加清单溯源，使结论可复核、来源可追。", "3. ")

    # --------------------------------------------------------- 3. 立项依据
    heading(doc, "三、立项依据（对应模板“1．项目的立项依据”）", 1)

    heading(doc, "1. 研究背景", 2)
    body(
        doc,
        "数字内容的可信性正在成为基础设施级的公共问题。生成式模型把伪造门槛降到几句话的程度："
        "扩散与自回归模型可在数秒内产出通过人眼检验的人像、商品图与新闻配图；局部修图工具则让拼接、"
        "复制移动、对象移除成为日常操作。与此同时，证据形态全面数字化，司法诉讼、保险理赔、电商维权、"
        "新闻核验与平台内容治理中，图像与音视频已成为主要事实载体。两者相遇，“这张图、这段录音是真的吗”"
        "被前所未有地频繁提出，却缺少与之匹配的技术回答。",
    )
    body(
        doc,
        "现有回答方式存在结构性错配。专业鉴定机构具备方法与资质，但数量有限、周期以周计、费用以千元计，"
        "无法覆盖海量日常纠纷；面向公众的检测工具则把问题简化为“输出一个概率”，既不给出来源与依据，"
        "也不说明适用边界。更关键的是，真实渠道中的文件几乎都经历过二次编码——社交平台转存、聊天软件"
        "压缩、屏幕截图另存，都会抹去取证赖以生存的痕迹。一个在标准数据集上表现良好的模型，遇到经过"
        "一轮重压缩的素材，检出能力可能下降一半以上，而这个前提用户完全不知道。",
    )
    body(
        doc,
        "因此，本阶段的核心矛盾不是“模型不够强”，而是“结论不被条件约束”。需要的不只是更高准确率，"
        "而是一套能回答三个问题的方法体系：这条证据在当前输入条件下有多少判别力？多条证据是相互印证"
        "还是彼此矛盾？最终意见的边界在哪里、依据是什么、能否被独立复核？本项目围绕这三个问题展开，"
        "并将频域伪影作为贯穿图像与音视频两类媒介的统一线索。",
    )

    heading(doc, "2. 频域线索的取证价值", 2)
    body(
        doc,
        "真实采集设备的成像链路会引入固定的频域印记：镜头与传感器的光学传递特性、传感器模式噪声、"
        "去马赛克插值带来的周期性谱结构，共同构成一份难以完全模拟的“频域指纹”。生成模型则在"
        "上采样、反卷积与注意力聚合过程中留下另一种印记——谱能量在高频段的异常衰减或规则化峰值，"
        "以及在局部窗口内与内容不匹配的伪影响应。研究表明，仅在离散余弦变换或傅里叶谱上做统计，"
        "即可对多类生成图像取得可观的判别力；而将频域统计与局部化网络结合，则能把“整图是否生成”"
        "推进到“哪里被生成”。这正是本项目将频域伪影分割作为核心模块的原因：它同时具备跨生成器的"
        "泛化潜力与像素级的定位能力，且不依赖特定生成模型的语义先验。",
    )
    body(
        doc,
        "对音视频而言，频域线索同样成立。语音合成与语音转换在声码器合成阶段引入的谐波结构异常、"
        "高频段能量分布偏移与相位不连续，在声谱图上表现为稳定的统计偏差；视频侧则可通过帧内频域一致性、"
        "帧间频谱残差与生理信号（rPPG）节律的联合分析，识别重放、换脸与全合成三类伪造。把图像、视频、"
        "音频三类频域证据纳入同一套条件化推理框架，是平台化的技术前提。",
    )

    heading(doc, "3. 国内外研究现状及发展动态", 2)
    body(doc, "围绕数字取证，国际学术界形成四条相对独立、近期又走向汇合的技术脉络。", indent=True)

    body(
        doc,
        "早期方法依赖手工设计的噪声、压缩与色彩一致性特征，泛化能力受限。MVSS-Net 引入多尺度与"
        "多视角监督，显著改善边缘定位质量；PSCC-Net 以渐进式、自校正的双分支结构建立检测与定位的耦合；"
        "TruFor 将噪声敏感指纹与 Transformer 架构结合，同时输出像素级异常图与可靠性图，成为应用最广的"
        "基线之一。近两年，研究重心转向摆脱语义特征依赖：SparseViT 提出以非语义为中心、参数高效的"
        "稀疏编码结构，论证语义信息对定位的干扰；FakeShield 引入多模态大模型，使定位结果具备可解释的"
        "论证能力。频域一侧，基于 DCT/FFT 统计的判别方法在跨生成器场景中展现出与空域方法互补的特性，"
        "为本项目的频域伪影分割提供了直接依据。",
        bold_prefix="（1）图像篡改定位与频域取证。",
    )
    body(
        doc,
        "以 NPR 为代表的工作发现，生成模型在图像中留下与真实相机成像不同的邻域像素关系，可通过"
        "学习到的伪影表征判别；UnivFD 借助大规模预训练视觉表征，在跨生成器泛化上取得明显进展；"
        "Effort 从生成过程本身设计线索，提升对未见模型的适应性。伴随而来的是评测体系的快速迭代："
        "GenImage 构建百万量级配对基准，AIDE、Chameleon 等工作则指出，现有检测器在真实渠道"
        "（重压缩、截图、二次编辑）上的性能远低于论文报告值，“已解决”的判断为时尚早。",
        bold_prefix="（2）AIGC 生成检测。",
    )
    body(
        doc,
        "语音反欺骗方向以 AASIST 系列为代表，通过图注意力建模频谱—时序联合表征，近年向轻量化与"
        "可扩展方向演进；视频侧围绕帧间时序一致性、光流残差与 rPPG 生理信号展开，后者利用真实人脸"
        "难以伪造的血容积脉冲节律作为独立证据源。这类模态的共同特点是单条链路极易被针对性攻击，"
        "必须与其他模态交叉验证才有意义。",
        bold_prefix="（3）音视频与生理信号取证。",
    )
    body(
        doc,
        "这是近两年增长最快的方向。可靠性一侧，保形预测被引入检测任务，以分布无关的方式为判定附加"
        "风险保证；解释一侧，TruthLens 提出统一视觉 grounding 框架，把判断落到具体区域，"
        "Locate-Then-Examine 论证了“先定位、再推理”的区域级范式对生成图像检测的提升；"
        "溯源一侧，围绕内容凭证的签名、验证与冲突分析开始形成独立研究问题。这些工作共同指向一个"
        "结论：取证的产出不应是一个分数，而应是一份可被检验的论证。",
        bold_prefix="（4）可靠性、解释与溯源。",
    )

    heading(doc, "4. 现有研究的不足与本项目的切入点", 2)
    body(doc, "综合上述脉络，本项目识别出五个尚未被系统性解决的缺口，构成立项理由：", indent=True)
    bullet(
        doc,
        "定位模型给出峰值响应，伪影模型给出判别置信，残差模型给出能量统计；直接加权平均在"
        "数学上不成立，而多数工具仍这么做。",
        "缺口一：各链路输出语义不可比。",
    )
    bullet(
        doc,
        "多数方法默认输入为原始文件，而真实渠道文件必然经历重编码；同一模型在原件与重编码件上"
        "检出率可相差数倍，工具却给出同等强度的结论。",
        "缺口二：输入质量未被建模为条件变量。",
    )
    bullet(
        doc,
        "在低质量、跨源、弱痕迹条件下，阴性结果信息量极低，却常被使用者理解为“证明为真”，"
        "这是当前误用风险最高的环节。",
        "缺口三：“未发现篡改”被当作肯定性结论。",
    )
    bullet(
        doc,
        "局部拼接检测与整图生成检测被混在同一评分中：生成图像可以没有任何局部拼接痕迹，"
        "定位链路的阴性结果因而不构成“非生成”的证据，但多数工具仍将其计入。",
        "缺口四：任务边界混乱。",
    )
    bullet(
        doc,
        "引入大模型生成分析意见后，文本易出现与证据不符的数字或推断，形成“解释性幻觉”，"
        "反而削弱结论的可采信度。",
        "缺口五：解释与数字脱钩。",
    )

    heading(doc, "5. 科学意义与应用价值", 2)
    body(
        doc,
        "科学意义在于，本项目把取证从“分类问题”重新表述为“条件化的证据推理问题”：以输入质量、"
        "类别先验与链路判别力为条件，求解证据在当前条件下的可用性与强度，并给出结论级的不确定性刻画。"
        "这一表述使“证据不足”成为可计算、可解释、可审计的输出，而不再是系统失败。频域伪影作为"
        "跨媒介的统一线索，则为图像、视频、音频三类证据的联合推理提供了共同的物理基础。",
    )
    body(
        doc,
        "应用价值体现在三个层面：面向个人与中小企业，提供低成本、可复核的初步技术意见，降低维权门槛；"
        "面向律所、保险、电商平台与基层执法单位，提供带完整性清单的检验记录，可直接作为内部审查依据；"
        "面向内容平台与媒体机构，提供批量化的真实性筛查与人工复核排序能力。项目最终形态是一套"
        "可私有化部署的取证智能体，不依赖任何单一商业服务。",
    )

    # --------------------------------------------- 4. 关键科学问题与研究内容
    heading(doc, "四、拟解决的关键科学问题、研究内容与总体框架", 1)

    heading(doc, "1. 拟解决的关键科学问题", 2)
    body(
        doc,
        "本项目聚焦“证据的可比性、结论的条件性、意见的可审计性”三者的统一，凝练为三个科学问题：",
        indent=True,
    )
    body(
        doc,
        "不同取证链路输出的量纲与语义互不相同，如何在缺乏联合标注的条件下建立可比尺度，"
        "使多证据融合在数学上成立、在工程上稳定？其本质是异质证据的度量对齐问题。",
        bold_prefix="问题一：异质证据的可比性。",
    )
    body(
        doc,
        "输入的重编码强度、容器量化方式与分辨率，会系统性改变各链路的判别力。如何把这些可观测属性"
        "转化为对证据强度的条件约束，使结论在高压缩输入上自动收缩、在高质量输入上充分释放？"
        "其本质是判别力随条件漂移的建模问题。",
        bold_prefix="问题二：质量与敏感度的耦合。",
    )
    body(
        doc,
        "取证结论需同时满足三点：判定可复现、边界可陈述、依据可追溯。如何设计机制，使自动生成的"
        "解释文本与底层数字严格一致，并使整个检验过程可被第三方独立验证？其本质是人机协同论证的"
        "可验证性问题。",
        bold_prefix="问题三：结论的可审计性。",
    )

    heading(doc, "2. 研究内容", 2)
    body(doc, "围绕上述问题，项目设置六项相互衔接的研究内容。", indent=True)

    body(
        doc,
        "构建频域伪影分割网络：以多尺度频谱分析（FFT 幅度谱、小波子带、DCT 分块统计）提取谱域特征，"
        "与空域局部伪影响应在特征金字塔上融合，输出像素级伪影置信图；通过频域扰动增强提升对重压缩"
        "与缩放的不变性。该模块同时为图像与视频帧提供统一输入。",
        bold_prefix="内容一：频域伪影分割（核心模块）。",
    )
    body(
        doc,
        "覆盖像素级定位、整图生成检测、视频时序与生理信号、音频反欺骗四类共十五条链路；为每条链路"
        "定义统一输出契约（打分、可信度、定位图、后端类型、耗时、告警），使上层融合与下游展示"
        "与具体模型解耦。",
        bold_prefix="内容二：多链路证据采集与统一契约。",
    )
    body(
        doc,
        "以条件算子形式刻画输入：从容器量化表与像素统计估计压缩质量，从网格与色度子采样痕迹估计"
        "压缩世代，从容器格式识别调色板量化等非 JPEG 编码路径，输出质量画像。该画像不参与真伪投票，"
        "而是作为后续所有证据的条件变量。",
        bold_prefix="内容三：输入质量画像与条件化。",
    )
    body(
        doc,
        "在公开基准与自建集上，按“类别 × 质量档 × 编码世代”分层测量各链路的检出率与误报率，"
        "形成敏感度曲面；据此为每个条件组合推导判定带与最小检出率门限，使系统明确“在什么条件下"
        "不宜下结论”。",
        bold_prefix="内容四：敏感度标定与判定带。",
    )
    body(
        doc,
        "按分析任务（局部篡改 / 整图生成）划分证据作用域，作用域外证据只做展示、不计权重；"
        "对生成检测引入互证门槛，要求至少两条原生链路同时越阈才允许给出“检出”结论；"
        "在音视频通道建立帧级与片段级的一致性判据。",
        bold_prefix="内容五：作用域隔离、互证融合与跨模态一致性。",
    )
    body(
        doc,
        "把融合结果、质量画像、敏感度、冲突与缺口编译为结构化证据摘要，约束语言模型在其范围内"
        "生成分析意见，并逐句执行数字接地校验；同时以哈希清单记录输入、模型权重、产物与代码版本，"
        "结合编码史与容器线索形成内容溯源结论。",
        bold_prefix="内容六：可解释意见、完整性与内容溯源。",
    )

    heading(doc, "3. 总体框架", 2)
    body(
        doc,
        "系统采用“接入—条件—证据—融合—解释—溯源”六层架构，层间以显式数据契约通信，"
        "任一层的替换不影响其他层：",
    )
    table(
        doc,
        ["层次", "职责", "关键产出"],
        [
            ["接入层", "文件类型嗅探、容器与后缀一致性校验、模态路由、任务模式选择", "规范化检材与任务上下文"],
            ["条件层", "质量画像、压缩世代估计、分辨率充分性判定", "条件向量 q（质量/世代/容器/短边）"],
            ["证据层", "频域伪影分割 + 十五条链路的并行推理与统一输出契约", "证据集合 E={打分, 可信度, 伪影图, 后端}"],
            ["融合层", "准入闸门、作用域隔离、条件化收缩、敏感度判定带、互证门槛", "判定 + 覆盖度 + 一致度 + 缺口"],
            ["解释层", "证据摘要编译、分析意见生成、数字接地校验", "四段式意见（结论/一致性/局限/复核要点）"],
            ["溯源层", "SHA-256 清单、权重摘要、代码版本、编码史与容器链路", "可独立验证的完整性清单"],
        ],
        widths=[50, 220, 180],
    )
    caption(doc, "表 1  系统六层架构与层间契约")

    heading(doc, "4. 重点与难点", 2)
    body(doc, "（1）重点一：频域伪影的可定位化。频域统计擅长判断“是否生成”，难点在于把谱域异常"
              "映射回像素级位置。项目采用频域—空域双分支融合与多尺度上采样对齐解决该问题。", indent=True)
    body(doc, "（2）重点二：异质证据的可比化。为不同链路设计可测量的判别力指标（等错误率与跨源一致性），"
              "并以此作为准入依据，而非依赖经验权重。", indent=True)
    body(doc, "（3）重点三：解释与数字的绑定。需要一套约束生成机制，使语言模型只能复述、不能创造，"
              "并对越界内容实施硬性剔除。", indent=True)

    body(doc, "（1）难点一：跨源泛化。模型在训练分布内表现优异、跨数据集急剧退化是普遍现象"
              "（项目前期实测某定位链路同源集等错误率 0.49，跨库升至 0.79），如何在不重训前提下"
              "识别并抑制这种退化，是核心技术难点。", indent=True)
    body(doc, "（2）难点二：卷积边界伪影。定位网络对非对齐尺寸输入会在图像边缘产生系统性高响应，"
              "在干净图片上即可画出明亮“边框”，制造假阳性。项目通过无重采样的对齐填充与边缘带"
              "衰减予以抑制，实测可将边界响应从内部的十余倍降至同量级。", indent=True)
    body(doc, "（3）难点三：音视频通道的判据设计。语音与视频的伪造痕迹在时域上高度不均匀，"
              "单帧判据噪声大；需要在帧级、片段级与模态级三个尺度上设计一致性约束，"
              "并给出可复核的置信区间。", indent=True)

    heading(doc, "5. 主要目标（可考核指标）", 2)
    body(
        doc,
        "项目以“结论可信”为第一目标。下表区分前期实测值与建设目标值，均需与数据集、判定带、"
        "误报约束同时出现：",
        indent=True,
    )
    table(
        doc,
        ["维度", "指标", "前期基础 / 现状", "建设目标"],
        [
            ["频域分割", "伪影分割图与人工标注的 IoU（内部测试集）", "模块已实现，指标标定中", "≥0.55"],
            ["定位能力", "拼接类检出率（原件，误报≤1%）", "90.7%（CASIA2）", "≥92%"],
            ["定位能力", "复制粘贴检出率（原件，误报≤1%）", "79.4%（CASIA2）", "≥85%"],
            ["鲁棒性", "重编码（q50）下检出率", "拼接 43.4% / 复制粘贴 11.1%", "拼接 ≥55%，条件化降级可解释"],
            ["生成检测", "误报率（GenImage 独立测试集）", "0.50%（1/199）", "≤0.5%，不外推"],
            ["生成检测", "需人工复核比例", "24.5%（49/200）", "≤20%"],
            ["视频通道", "帧级伪造定位判据与 rPPG 一致性", "链路已搭建，指标标定中", "形成可复核判据与置信区间"],
            ["音频通道", "语音反欺骗检出率（内部测试集）", "链路已搭建，指标标定中", "≥85%"],
            ["内容溯源", "输入可给出编码史结论的比例", "100%（量化表/世代/容器）", "100%，并输出溯源链"],
            ["结论可信", "低质量输入下的武断结论数", "经门限抑制为 0", "保持 0"],
            ["可审计", "检验记录可复现率（含代码版本与权重摘要）", "100%", "100%"],
            ["工程性", "单张 850×1133 图像端到端耗时", "约 10 s（8 GB 显存）", "≤8 s"],
        ],
        widths=[55, 175, 130, 135],
    )
    caption(doc, "表 2  主要考核指标（实测值与建设目标值分列，均需附条件说明）")

    # ------------------------------------------------------ 5. 研究方案
    heading(doc, "五、拟采取的研究方案与技术路线", 1)

    heading(doc, "1. 研究方法：八个相互约束的方法组件", 2)
    body(
        doc,
        "本项目的方法体系不是若干模型的简单堆叠，而是围绕“条件—证据—结论”三层关系设计的八个"
        "相互约束的组件。命名如下（括号内为英文缩写，便于论文撰写）：",
    )

    body(
        doc,
        "以多尺度频谱分析提取谱域特征，与空域残差分支在特征金字塔上融合，输出伪影置信图；"
        "训练阶段引入频域扰动增强（重压缩、缩放、加噪）以提升不变性：",
        bold_prefix="方法一：频域伪影分割（FAS, Frequency-domain Artefact Segmentation）。",
    )
    formula(doc, "F = Conv1x1( [FFT(I), Wavelet(I), DCT-blocks(I)] ) ⊕ G_noise(I)", "(1)")
    formula(doc, "M = σ( Up( Fusion(F) ) ),    L = L_seg + λ·L_spec", "(2)")
    body(
        doc,
        "其中谱域分支提供跨生成器的判别力，空域分支提供边界精度，二者互补。该模块的输出同时作为"
        "后文条件化融合的一条独立证据。",
        indent=True,
    )

    body(
        doc,
        "对每条链路的原始打分 s，引入由输入质量 q、压缩世代 g 与容器类型 c 决定的收缩因子 φ∈[0,1]，"
        "将证据强度向中性值收缩：",
        bold_prefix="方法二：质量条件化证据收缩（QCES）。",
    )
    formula(doc, "s' = 0.5 + (s − 0.5) · φ(q, g, c),    φ = Π_k φ_k", "(3)")
    body(
        doc,
        "条件越差，证据越“不敢表态”，而不是简单乘一个权重。与加权平均相比，收缩保持判定方向、"
        "只降低幅度，避免低质量样本被其他链路带偏。",
        indent=True,
    )

    body(
        doc,
        "在标定阶段按“类别 × 质量档 × 世代”分层测量检出率，取最差类别作为该条件下的期望检出率，"
        "据此选择判定带：",
        bold_prefix="方法三：敏感度感知判定带（SACB）。",
    )
    formula(doc, "TPR̂(q) = min_{cat∈C} TPR(q, cat),    band = [l(q), u(q)]", "(4)")
    body(
        doc,
        "当 TPR̂(q) 低于门限 τ（本项目取 0.60）时，系统不输出“未发现篡改”这一肯定性结论，"
        "仅给出“无法判定”。该约束把阴性结果的可信度变成显式条件。",
        indent=True,
    )

    body(
        doc,
        "以等错误率与跨源一致性作为准入指标，对不满足阈值的链路将权重置零；被拦下的链路仍以"
        "“辅助参考”形式呈现，提供线索但不参与判定：",
        bold_prefix="方法四：准入闸门（ACG）。",
    )
    formula(doc, "w_i = 0  if  EER_i > 0.35  or  uniq_i < 0.20", "(5)")

    body(
        doc,
        "按任务模式划分证据作用域，作用域外证据不计权重；对生成任务追加互证门槛 k：",
        bold_prefix="方法五：作用域隔离与互证门槛（TSG）。",
    )
    formula(doc, "E_m = {e_i | scope(e_i) ∈ S(m)},   verdict=生成  iff  |{i: s'_i ≥ θ_i, native_i}| ≥ k", "(6)")
    body(
        doc,
        "生成图像可以没有局部拼接痕迹，因此定位链路的阴性结果在生成任务中不构成反证。"
        "项目前期在生成检测任务上验证了该门槛对误报的抑制效果：误报由 1.01% 降至 0.50%，"
        "检出率相应由 95.5% 调整至 75.0%，其余样本转入“需复核”。这是一次以召回换可信度的"
        "显式取舍，结题阶段将通过对齐真实渠道分布收窄该代价。",
        indent=True,
    )

    body(
        doc,
        "对定位图实施两项处理：一是在不重采样的前提下将输入边缘复制填充至网络步长的整数倍，"
        "消除分块折叠；二是对最外圈 L 像素响应按不可靠处理，并以半透明叠加替代纯热力图呈现：",
        bold_prefix="方法六：边界伪影抑制与叠加可视化（BAA）。",
    )
    formula(doc, "M'(x,y)=0 if (x,y)∈∂L(Ω),   V = (1−αM')⊙I + αM'⊙JET(M')", "(7)")
    body(
        doc,
        "α 随响应强度变化，使无响应区域保持原始像素，同时解决“热力图看不清原图”与"
        "“边框被误读为篡改”两个问题。",
        indent=True,
    )

    body(
        doc,
        "将融合结果编译为结构化证据摘要，约束语言模型只在其范围内复述，并逐句执行数字接地校验："
        "任一句出现无法溯源的数字、内部字段名或未执行的链路名，整句丢弃并回落模板：",
        bold_prefix="方法七：数字接地的意见生成（GNV）。",
    )
    formula(doc, "keep(s) ⇔ ∀ n ∈ Num(s), ∃ v ∈ Values(D) : |n − v| ≤ ε", "(8)")

    body(
        doc,
        "对输入文件、模型权重、全部产物与代码版本计算摘要并写入清单，结合编码史与容器链路形成"
        "溯源结论，使检验记录可被第三方独立复算：",
        bold_prefix="方法八：完整性溯源清单（PIM）。",
    )
    formula(doc, "manifest = { SHA256(input), SHA256(weights), SHA256(artifacts), rev(code) }", "(9)")

    heading(doc, "2. 技术路线", 2)
    body(
        doc,
        "整体路线为“接入与规范化 → 质量条件化 → 频域伪影分割与多链路并行取证 → 作用域隔离与"
        "互证融合 → 条件化判定 → 可解释意见与溯源 → 人工复核闭环”，七个阶段在原型系统中已贯通，"
        "音视频通道按阶段接入：",
    )
    table(
        doc,
        ["阶段", "主要工作", "关键技术与判据", "产物"],
        [
            ["S1 接入规范化", "容器与后缀一致性校验、模态路由、任务模式绑定", "文件头嗅探优先于扩展名；格式不符时显式提示", "规范检材 + 任务上下文"],
            ["S2 质量条件化", "压缩质量、编码世代、容器类型、短边充分性", "量化表反演 + 网格/色度子采样痕迹 + 调色板检测", "条件向量 q"],
            ["S3 频域分割", "谱域特征提取、双分支融合、伪影置信图输出", "FFT/小波/DCT + 频域扰动增强", "伪影置信图 M"],
            ["S4 多链路取证", "十八条链路按资源档位调度，原生权重优先", "重载链路串行化 + 内存阈值降级，避免进程级崩溃", "证据集合 E"],
            ["S5 准入与隔离", "等错误率/唯一性准入、跨任务证据剔除", "权重置零但保留展示；作用域外不计权重", "加权证据池"],
            ["S6 条件化融合", "收缩、判定带、互证门槛、跨模态一致性", "极值聚合保留召回，互证抑制武断", "判定 + 覆盖度 + 一致度"],
            ["S7 解释与溯源", "证据摘要编译、接地校验、完整性清单", "数字接地、字段名过滤、哈希清单", "分析意见 + 溯源清单"],
        ],
        widths=[58, 150, 175, 95],
    )
    caption(doc, "表 3  七阶段技术路线与判据")

    heading(doc, "3. 实验设计与评价方法", 2)
    body(
        doc,
        "数据：以 CASIA2（拼接与复制粘贴）、GenImage（生成—真实配对，独立测试划分）为主基准，"
        "音频采用公开反欺骗数据集与自录音频，视频采用公开深伪数据集与人脸视频片段；辅以自建真实"
        "渠道集（手机拍摄、平台转存、截图另存、聊天软件压缩），用于考察真实分布性能。所有阈值与"
        "判定带仅在开发集确定，测试集一次性使用，开发与测试文件以 SHA-256 校验无重叠。",
    )
    body(
        doc,
        "指标：检出率（在误报≤1%约束下）、等错误率、误报率、分割 IoU、覆盖度、跨链路一致度、"
        "“需人工复核”比例、端到端延迟与显存峰值。所有结果同时报告条件（质量档、世代、类别、模态）。",
    )
    body(
        doc,
        "统计：方法对比一律采用配对检验——同一批样本上比较两种策略，使用 McNemar 检验判断差异"
        "显著性，并以 bootstrap 计算检出率差的置信区间；不以单一 AUC 作为结论依据。该规范已固化为"
        "项目内评测脚本，保证结果可比、可复现。",
    )

    heading(doc, "4. 可行性分析", 2)
    body(
        doc,
        "技术可行性：项目已完成原型系统并在本地环境端到端跑通，多链路证据采集、质量条件化、"
        "条件化融合与可解释意见生成四个环节均已实现并有回归测试覆盖；频域伪影分割与音视频通道"
        "已完成链路搭建与数据接口对接，具备在项目周期内完成标定与迭代的条件。",
    )
    body(
        doc,
        "数据可行性：CASIA2、GenImage 等公开基准可直接获取；真实渠道数据通过与导师课题组合作"
        "收集，仅使用脱敏后的图像、音频与其来源标注（平台、压缩方式），不涉及个人信息。",
    )
    body(
        doc,
        "算力可行性：单张 850×1133 图像在 8 GB 显存的消费级 GPU 上约 10 秒完成全链路分析，"
        "音视频通道采用抽帧与分段推理控制开销；模型侧以推理为主，训练需求集中于频域分割分支，"
        "可在实验室现有设备完成。",
    )
    body(
        doc,
        "团队可行性：团队已具备计算机视觉、后端工程与前端产品的完整分工，原型系统的架构设计、"
        "评测脚本与文档体系均由本团队独立完成，具备在项目周期内推进迭代的能力。",
    )

    # ------------------------------------------------------ 6. 特色与创新
    heading(doc, "六、本项目的特色与创新点", 1)
    body(
        doc,
        "生成痕迹在频域比在空域更稳定：上采样、反卷积与注意力聚合留下的谱能量偏移，对重压缩与"
        "缩放具有更强的鲁棒性。本项目将频域统计由“整图判别”推进到“像素级分割”，通过谱域—空域"
        "双分支融合与多尺度对齐，把谱域异常映射回具体区域；该模块同时服务于图像与视频帧，"
        "并以声谱域统计支撑音频通道。与仅依赖语义特征的定位方法相比，该路线对内容语义不敏感，"
        "对未见生成器具有更好的迁移潜力。",
        bold_prefix="创新点一（方法层）：频域伪影的可定位化，把跨生成器线索落到像素与帧。",
    )
    body(
        doc,
        "现有工具在结果页写一行“低质量图片结果可能不准”，本质是把不确定性推给用户。本项目将"
        "质量画像作为条件变量进入判定：证据强度随条件收缩、判定带随条件切换、肯定性结论随条件禁用。"
        "系统因此在高压缩输入上主动给出“无法判定”，而不是一个看起来精确的 0.37。与需要额外校准集"
        "重训的分布无关方法相比，本方案可直接叠加在任意链路上。",
        bold_prefix="创新点二（方法层）：质量条件化的证据推理，而非事后免责。",
    )
    body(
        doc,
        "开源工具与商业产品普遍采用“分数加权 + 阈值”的线性范式，其中隐含两个未经检验的假设："
        "各链路输出同质、各链路相互独立。本项目用准入闸门处理同质性，用作用域隔离与互证门槛处理"
        "独立性，并把被拦下的链路降级为“辅助参考”而非删除；再以完整性清单与编码史线索把结论"
        "接到可复算的溯源链上。整套设计使“单模型高分即定性”这一最常见误用无法发生，"
        "同时保证意见可读、记录可审。",
        bold_prefix="创新点三（体系层）：以证据治理与溯源清单替代分数堆叠。",
    )

    # -------------------------------------------------------- 7. 预期成果
    heading(doc, "七、预期成果形式", 1)
    bullet(doc, "SCI 论文 1 篇（目标方向：多媒体取证 / 可信人工智能），会议论文 1 篇。")
    bullet(doc, "软件著作权 2 项（多模态取证智能体系统、质量条件化评测工具链）。")
    bullet(doc, "申请发明专利 1 项（频域伪影分割与质量条件化的多链路证据融合方法）。")
    bullet(doc, "开源发布：系统与评测脚本以宽松许可开源，配套中文技术报告与复现指南。")
    bullet(doc, "竞赛与交流：参加“互联网+”、挑战杯或相关技术竞赛；参加国内学术会议 1 次。")

    # -------------------------------------------------------- 8. 参考文献
    heading(doc, "八、主要参考文献", 1)
    refs = [
        "Guillaro F., Cozzolino D., Sud A., Dufour R., Verdoliva L. TruFor: Leveraging All-Round "
        "Clues for Trustworthy Image Forgery Detection and Localization. ICLR 2023.",
        "Chen X., Dong C., Ji J., Cao J., Li X. Image Manipulation Detection by Multi-View "
        "Multi-Scale Deep Learning (MVSS-Net). ICCV 2021.",
        "Liu X., Liu Y., Chen J., Liu X. PSCC-Net: Progressive Spatio-Channel Correlation Network "
        "for Image Manipulation Detection. IEEE TCSVT, 2022.",
        "Frank J., Eisenhofer T., Schönherr L., Fischer A., Kolossa D., Holz T. Leveraging "
        "Frequency Analysis for Deep Fake Image Recognition. ICML 2020.",
        "Durall R., Keuper M., Pfreundt F.-J., Keuper J. Unmasking DeepFakes with Simple Features. "
        "arXiv:1911.00686, 2019.",
        "Wang S.-Y., Wang O., Zhang R., Owens A., Efros A. A. CNN-Generated Images Are Surprisingly "
        "Easy to Spot... But Not for the Reason You Think. CVPR 2020.",
        "Tan C., Zhao Y., Wei S., Gu G., Liu P., Wei Y. Rethinking the Up-Sampling Operations in "
        "CNN-based Generative Network for Generalizable Deepfake Detection (NPR). CVPR 2024.",
        "Ojha U., Li Y., Lee Y. J. Towards Universal Fake Image Detectors that Generalize Across "
        "Generative Models (UnivFD). CVPR 2023.",
        "Guo X., et al. SparseViT: Nonsemantics-Centered, Parameter-Efficient Image Manipulation "
        "Localization through Sparse-Coding Transformer. arXiv:2412.14598, 2024.",
        "Xu Z., et al. FakeShield: Explainable Image Forgery Detection and Localization via "
        "Multi-modal Large Language Models. arXiv:2410.02761, 2024.",
        "Kundu S., et al. TruthLens: Visual Grounding for Universal DeepFake Reasoning. "
        "arXiv:2503.15867, 2025.",
        "Ji X., et al. Locate-Then-Examine: Grounded Region Reasoning Improves Detection of "
        "AI-Generated Images. arXiv:2510.04225, CVPR 2026.",
        "Jung J., Heo H., Tak H., Shim H., Yoon J. AASIST: Audio Anti-Spoofing using Integrated "
        "Spectro-Temporal Graph Attention Networks. ICASSP 2022.",
        "Towards Scalable AASIST: Refining Graph Attention for Speech Deepfake Detection. "
        "arXiv:2507.11777, 2025.",
        "Zhu M., et al. GenImage: A Million-Scale Benchmark for Detecting AI-Generated Images. "
        "NeurIPS 2023 (Datasets and Benchmarks).",
        "Yan Z., et al. A Calibrated Prediction Set in Fault Detection with Risk Guarantees via "
        "Significance Tests. arXiv:2508.01208, 2025.",
        "Rössler A., Cozzolino D., Verdoliva L., Riess C., Thies J., Nießner M. FaceForensics++: "
        "Learning to Detect Manipulated Facial Images. ICCV 2019.",
    ]
    for index, ref in enumerate(refs, 1):
        para = doc.add_paragraph()
        fmt = para.paragraph_format
        fmt.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        fmt.line_spacing = Pt(18)
        fmt.left_indent = Pt(24)
        fmt.first_line_indent = Pt(-24)
        run = para.add_run(f"[{index}] {ref}")
        set_run_font(run, BODY_FONT, 9)

    # ------------------------------------------------------------ 附录
    doc.add_page_break()
    heading(doc, "附录 A  组员分工与交付节奏", 1)
    table(
        doc,
        ["角色", "负责章节", "交付物", "建议排期"],
        [
            ["项目负责人", "总体框架、创新点、关键科学问题；全文统稿", "第二、四、六章定稿；术语一致性", "第 1–2 周"],
            ["成员 A（算法）", "频域伪影分割、研究方法、技术路线 S1–S6", "第五章 1–2 节；公式与伪代码；方法对照表", "第 1–2 周"],
            ["成员 B（评测）", "实验设计与评价方法、指标表", "第五章 3 节；表 2 全部数字及其条件说明", "第 2 周"],
            ["成员 C（文献）", "立项依据、国内外研究现状、参考文献", "第三章；文献 15–20 条，含近两年工作", "第 1–2 周"],
            ["成员 D（工程/产品）", "可行性分析、预期成果、系统截图与演示脚本", "第五章 4 节；演示录屏；软著材料清单", "第 2–3 周"],
            ["成员 E（交叉/行业）", "应用场景与需求论证、伦理与合规表述", "第一章 5 节素材；场景案例 2–3 个", "第 2 周"],
        ],
        widths=[76, 150, 150, 70],
    )
    caption(doc, "表 A1  分工建议（按现有五人团队规模，可按实际人数合并）")

    heading(doc, "附录 B  术语与模块对照", 1)
    table(
        doc,
        ["系统模块", "规范表述", "说明"],
        [
            ["频域/小波/噪声链路", "频域伪影分割（FAS）", "谱域统计与局部残差联合，输出伪影置信图"],
            ["质量画像模块", "输入质量画像与条件化", "从量化表与像素统计估计质量、世代与容器类型"],
            ["证据权重收缩", "质量条件化证据收缩（QCES）", "把条件写进证据强度，而非事后免责"],
            ["判定带配置", "敏感度感知判定带（SACB）", "按最差类别标定，低于门限不出肯定性结论"],
            ["准入闸门", "准入闸门（ACG）", "以等错误率与跨源一致性决定链路是否参与判定"],
            ["任务隔离与互证", "作用域隔离与互证门槛（TSG）", "任务之间不越界，单一链路不作数"],
            ["对齐与边界处理", "边界伪影抑制与叠加可视化（BAA）", "无重采样对齐与边缘带衰减"],
            ["分析意见生成", "数字接地的意见生成（GNV）", "只可复述，越界整句丢弃"],
            ["完整性清单", "完整性溯源清单（PIM）", "输入、权重、产物、代码版本全部可复算"],
        ],
        widths=[115, 135, 175],
    )
    caption(doc, "表 B1  术语对照（正文统一使用右列表述）")

    heading(doc, "附录 C  统稿口径", 1)
    body(
        doc,
        "全篇按“前期基础—研究内容—建设目标”三段式组织：前期基础只写已完成并验证的内容，"
        "研究内容写本期开展的工作，建设目标写结题时的可考核值。同一项能力在各章节中的完成度"
        "表述保持一致，不出现相互矛盾的描述。",
        bold_prefix="① 完成度分层。",
    )
    body(
        doc,
        "凡出现性能数字，须同时给出数据集、判定带、误报约束与类别，例如“复制粘贴类在重编码条件下"
        "检出率 11.1%（CASIA2、q50、误报≤1%）”。表 2 已按该规范填写，扩写时沿用即可。",
        bold_prefix="② 数字须带条件。",
    )
    body(
        doc,
        "生成检测的互证门槛会降低召回，这是以可信度换召回的主动设计。论述时应说明取舍依据与"
        "后续收窄路径（对齐真实渠道分布、扩充训练数据），体现方法的自觉性而非能力短板。",
        bold_prefix="③ 取舍要主动说明。",
    )
    body(
        doc,
        "参考文献按 GB/T 7714 格式排列，近两年工作注明预印本编号或会议年份；引用他人方法时统一"
        "表述为“借鉴其思想”“参考其框架”，自有贡献单独成句，避免与他人工作混写。",
        bold_prefix="④ 引用要规范。",
    )
    body(
        doc,
        "正文使用功能名（图像篡改定位、频域伪影分割、多视角篡改检测等），模型代号仅在技术路线的"
        "括号中标注一次，附录 B 用于核对，不进入正文表述。",
        bold_prefix="⑤ 术语要统一。",
    )

    doc.save(path)


if __name__ == "__main__":
    build(r"E:\project\jianwei-forensic-agent\docs\鉴微知著-大创申报书撰写素材包.docx")
    print("saved")