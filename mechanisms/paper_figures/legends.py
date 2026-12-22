"""Chinese word-processor plates with bilingual standalone legends."""
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
from docx.shared import Mm,Pt,RGBColor
from docx.oxml import OxmlElement
from pypdf import PdfReader,PdfWriter
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'
plates=[
('01_patient_relations','2',
'冻结编码器对患者间相似关系的保留',
'（a）在 BLCA 五折验证集的 380 名患者中，提取第 60 轮模型的病理（W）、转录组（R）、融合（F）和协同（S）表征。W、R、F 共享池化器，S 使用独立池化器。（b）固定输入目标，同步置换表征矩阵的行与列。切片和节点图均为示意。',
'（c）第 0 折的每个分支按输入关系独立排序，同一行的三幅热图沿用相同顺序。每组 4 人，白色对角格隐藏组内关系。（d）密度图汇总五折的 14,250 个折内患者对，虚线表示两轴取值相等。U 为去对角、U 中心化并归一化后的核对齐，按折等权平均。错配列每折固定置换一次。S 的 U 对齐仅用于事后诊断。',
'Preservation of pairwise patient similarities by the frozen encoder',
'(a) Pre-projection CLS representations from epoch 60 for 380 patients in five BLCA validation folds. The pathology (W), transcriptomic (R) and fusion (F) branches share a pooling module. The S branch uses separate parameters. (b) The input target is held fixed while the output kernel undergoes a simultaneous row and column permutation. Slides and graphs are schematic.',
'(c) In fold 0, the input target determines the order separately for each branch. All three matrices in a row use that order. Each group contains four patients. Within-group cells are masked in white. (d) Density maps pool 14,250 unordered within-fold pairs. Dashed lines indicate equality. U denotes the mean across folds of normalized alignment after diagonal removal and U-centering. The shuffled column uses one fixed permutation per fold. U alignment for S is a post hoc diagnostic.'),
('02_cross_modal_response','3',
'病理与 RNA 交叉配对下的表征和生存预测响应',
'（a）在 BLCA 每个验证折内，将 76 份病理输入与 76 份 RNA 逐一组合。五折共 28,880 个组合，其中 380 个为患者原始配对，28,500 个为人工错配。（b）从中心化响应中扣除病理和 RNA 主效应，得到交互残差。前两图为示意。',
'（c）第 0 折每格汇总 4 份病理与 4 份 RNA 的 16 个组合。颜色表示交互残差平方范数的组均值除以该输出的总方差。两轴分别按各自模态排序。（d）同一验证折内，S 的交互方差占比均高于 F。（e）五折等权平均后，S 的交互占比为 8.096%，病理主效应占 86.438%。生存头四段线性输出与最终风险的交互占比分别为 0.398% 和 0.863%。该分解描述冻结模型对重组输入的响应，不能据此推断预后增益。',
'Representation and survival responses to crossed pathology and RNA inputs',
'(a) All 76 pathology inputs were crossed with all 76 RNA profiles within each BLCA validation fold. Of 28,880 combinations, 380 retained the original pairing and 28,500 were recombined. (b) Subtracting the two main effects from the centered output isolates the interaction residual. Panels a and b are schematic.',
'(c) Each fold-0 cell averages the squared residual norm over 16 combinations of four pathology inputs and four RNA profiles, divided by the total variance of the respective output. The two axes are ordered separately by modality. (d) The interaction fraction was higher in S than in F in all five folds. (e) Across equally weighted folds, interaction accounted for 8.096% of the variance of S and the pathology main effect for 86.438%. The corresponding interaction fractions were 0.398% for the four logits and 0.863% for the final risk. Responses to recombined inputs do not establish prognostic benefit.'),
('03_kernel_controls','S1',
'高维核对齐与乘积目标的合成对照',
'（a）两组相互独立的高斯特征各含 32 个样本、1,536 个维度。上排为中心化并归一化的核，下排为去对角、U 中心化后再次归一化的核。展示首次模拟。（b）两种条件各重复 128 次。共享信号组在独立噪声上加入同一五维潜变量的不同线性投影。每点为一次模拟，菱形为均值。',
'（c）均衡二元异或的四种输入组合各重复 8 次。与异或目标核相比，加性核的普通对齐为 0.000，乘积核为 1.000。（d）构造 8 个 RNA 样本两两等距的反例。病理核与乘积核归一化后的患者对分量符号相反，U 对齐为 −1.000。该反例说明乘积目标本身无法保证提取纯协同信息。',
'Synthetic controls for high-dimensional alignment and product targets',
'(a) Independent Gaussian inputs with 32 samples and 1,536 features per modality in the first simulation. The upper row shows centered, normalized kernels. The lower row shows renormalized kernels after diagonal removal and U-centering. (b) Each condition was simulated 128 times. The shared-signal condition adds distinct linear projections of a common five-dimensional latent variable to independent noise. Points indicate simulations and diamonds indicate means.',
'(c) Each of the four balanced binary input pairs was repeated eight times. Full alignment with the XOR target kernel was 0.000 for the additive kernel and 1.000 for the product kernel. (d) For eight equidistant RNA samples, the normalized pairwise components of the pathology and product kernels have opposite signs, giving U alignment of −1.000. This construction shows why a product target alone cannot guarantee the isolation of pure synergy.'),
('04_alignment_decomposition','S2',
'普通核对齐的组成及其对样本量的敏感性',
'（a）用模拟数据将两个中心化、单位范数的核各自分解为三个正交分量。同类分量的内积相加等于普通对齐。公共项等于均匀随机置换一个核的行列时的期望对齐。对角强度项描述个体自相似性的偏离，患者对项保留其余成对结构。',
'（b）固定 BLCA 第 60 轮模型，在每个 76 人验证折内重复 64 次无放回抽取 32 人，每次重新计算输入与表征核。先求折内均值，再对五折等权平均。（c）圆点表示各折或各子样本的患者对项，菱形和右侧数字表示均值。S 的普通对齐由 0.768 升至 0.846，患者对项由 0.032 降至 0.007。该项保留原始核的尺度，与图 2 的归一化 U 对齐不同。子样本相互重叠，结果仅描述验证时的样本量效应。',
'Components of full kernel alignment and sensitivity to sample size',
'(a) Two simulated centered kernels of unit Frobenius norm are each decomposed into three orthogonal components. Inner products between corresponding components sum to full alignment. The common term equals the expected alignment under a uniform simultaneous row and column permutation of one kernel. The radial term captures deviations in self-similarity. The pairwise term captures the remaining structure.',
'(b) With the BLCA epoch-60 model fixed, 64 subsets of 32 patients were drawn without replacement within each validation fold of 76 patients. All kernels were recomputed per draw. Subset means were first computed within folds and then averaged across folds. (c) Circles show individual folds or subsets. Diamonds and numbers show means. For S, full alignment rose from 0.768 to 0.846 as the pairwise term fell from 0.032 to 0.007. This term retains the original scale, unlike normalized U alignment in Fig. 2. Subsets overlap. The comparison concerns sample size at evaluation.')]
def main():
    doc=Document()
    sec=doc.sections[0]
    sec.page_width=Mm(215.9);sec.page_height=Mm(279.4)
    sec.left_margin=sec.right_margin=sec.top_margin=sec.bottom_margin=Mm(25.4)
    doc.core_properties.title='HistoOmics-MI-Surv 机制实验图版'
    doc.core_properties.author='HistoOmics-MI-Surv'
    node=OxmlElement('w:doNotAutoCompressPictures')
    doc.settings.element.append(node)
    for name,pt,bold in [('Normal',11,False),('Figure title',12,True),('Figure legend',11,False)]:
        f=doc.styles[name] if name in doc.styles else doc.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
        f.font.name='Times New Roman'
        f.element.rPr.rFonts.set(qn('w:eastAsia'),'宋体')
        f.font.size=Pt(pt);f.font.bold=bold;f.font.color.rgb=RGBColor(0,0,0)
        para=f.paragraph_format
        para.space_before=para.space_after=Pt(0);para.line_spacing=1.17
        para.widow_control=True
    captions=[]
    for i,(base,number,title,z1,z2,en,e1,e2) in enumerate(plates):
        caption='图 '+number+'　'+title
        captions.extend(['## '+caption,z1,z2,'## Figure '+number+'. '+en,e1,e2])
        im=doc.add_paragraph()
        im.alignment=WD_ALIGN_PARAGRAPH.CENTER
        im.paragraph_format.line_spacing=1.0
        im.paragraph_format.keep_with_next=True
        im.paragraph_format.page_break_before=bool(i)
        sh=im.add_run().add_picture(str(OUT/'png'/(base+'_zh.png')),width=Mm(165.1))
        sh._inline.docPr.set('descr',title)
        cp=doc.add_paragraph(caption,style='Figure title')
        cp.alignment=WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.keep_with_next=True
        cp.paragraph_format.space_before=Pt(9)
        cp.paragraph_format.space_after=Pt(6)
        for z in [z1,z2]:
            lp=doc.add_paragraph(z,style='Figure legend')
            lp.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
            lp.paragraph_format.space_after=Pt(3)
    doc.save(OUT/'论文机制图与图注.docx')
    (OUT/'Captions_zh_en.md').write_text('\n\n'.join(captions)+'\n',encoding='utf8')
    for lang in ('zh','en'):
        pdf=PdfWriter()
        for base,*_ in plates:
            src=PdfReader(OUT/'pdf'/(base+'_'+lang+'.pdf'))
            assert len(src.pages)==1
            pdf.add_page(src.pages[0])
        pdf.add_metadata({'/Title':'HistoOmics-MI-Surv | BLCA | '+lang.upper()})
        pdf.write(OUT/('BLCA_W5_figures_'+lang+'.pdf'))
if __name__=='__main__':main()

