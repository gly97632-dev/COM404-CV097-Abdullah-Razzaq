"""Create the English two-page report from the recorded experiment."""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
import json

ROOT=Path(__file__).resolve().parent
m=json.loads((ROOT/"results/metrics.json").read_text())
W,H=A4
c=canvas.Canvas(str(ROOT/"report.pdf"), pagesize=A4)
c.setTitle("CV-097 | PCA vs LDA projections of handwritten digits")
navy=HexColor("#21354A"); teal=HexColor("#217E80"); grey=HexColor("#495965"); pale=HexColor("#E7F1EF")
M=42
def para(text,x,y,width,size=10.5,leading=15):
    p=Paragraph(text, ParagraphStyle("body",fontName="Helvetica",fontSize=size,leading=leading,textColor=navy))
    _,h=p.wrap(width,1000); p.drawOn(c,x,y-h); return y-h
def header(number,title):
    c.setFillColor(teal); c.rect(0,H-10,W,10,fill=1,stroke=0)
    c.setFillColor(grey); c.setFont("Helvetica-Bold",10)
    c.drawString(M,H-40,"COM404  /  COMPUTER VISION  /  CV-097")
    c.setFont("Helvetica",10); c.drawRightString(W-M,H-40,f"{number} / 2")
    c.setFillColor(navy); c.setFont("Helvetica-Bold",22); c.drawString(M,H-74,title)
    c.setFont("Helvetica",11); c.drawString(M,H-94,"Abdullah Razzaq Hussein Abbas  |  Al-Farabi University")
    c.setStrokeColor(HexColor("#B8C4C7")); c.line(M,H-108,W-M,H-108)
    return H-128
def section(title,txt,y):
    c.setFillColor(teal); c.setFont("Helvetica-Bold",12); c.drawString(M,y,title)
    return para(txt,M,y-10,W-2*M)-25
def footer():
    c.setStrokeColor(HexColor("#B8C4C7")); c.line(M,39,W-M,39)
    c.setFillColor(grey); c.setFont("Helvetica",9); c.drawString(M,25,"Semeion dataset  |  Stratified image-level split  |  Seed 97")
y=header(1,"PCA vs LDA for handwritten digits")
y=section("Problem","Compare how two- and nine-dimensional linear projections preserve digit identity for classification. PCA uses variance without class labels; LDA uses labels to focus on separation.",y)
y=section("Data and source","The original Semeion dataset from UCI contains 1,593 binary 16 x 16 images with 256 pixel features and ten digit classes. The stratified 70/30 split contains 1,115 training and 478 test images (random seed 97). The unmodified source files are bundled under data/ and credited under CC BY 4.0.",y)
y=section("Method","Fit nine-component PCA and LDA exclusively on the training set. Transform the test set with each fitted projection; use the first 2 or 9 coordinates with a Euclidean 5-nearest-neighbor classifier (k = 5). Run t-SNE (perplexity 30) on the same test images for a separate visualization, without using it for classification.",y)
c.setFillColor(teal); c.setFont("Helvetica-Bold",12); c.drawString(M,y,"Held-out classification accuracy")
y-=14
columns=[M+12,M+190,M+298,M+420]
for i,r in enumerate([None]+m["accuracy"]):
    y-=30
    c.setFillColor(navy if r is None else pale if r["method"]=="LDA-9" else HexColor("#F3F6F7") if i%2 else white)
    c.rect(M,y,W-2*M,30,fill=1,stroke=0)
    c.setFillColor(white if r is None else navy); c.setFont("Helvetica-Bold" if r is None or r["method"]=="LDA-9" else "Helvetica",10)
    cells=["Projection","Dimensions","Correct / 478","Accuracy"] if r is None else [r["method"],str(r["dimensions"]),str(r["correct"]),f"{100*r['accuracy']:.2f}%"]
    for x,t in zip(columns,cells): c.drawString(x,y+11,t)
y-=24
y=section("Fisher criterion (first LDA direction)",f"J = S<sub>B</sub> / S<sub>W</sub> = <b>{m['fisher_j_lda1']:.4f}</b> on the training set. Here S<sub>B</sub> = sum of class sizes times squared deviations of class means from the overall mean; S<sub>W</sub> = sum of squared deviations from each class mean. The ratio measures separation relative to within-class spread.",y)
assert y>40,y
footer();c.showPage()

y=header(2,"Visual comparison and interpretation")
# Three matched test-set figures, with commentary in the fourth panel.
pw=(W-2*M-13)/2; ph=pw*4.3/5.6
for f,x,top in [("pca_2d",M,y),("lda_2d",M+pw+13,y),("tsne_2d",M,y-ph-12)]:
    c.drawImage(str(ROOT/"results"/(f+".png")),x,top-ph,width=pw,height=ph,mask="auto")
x=M+pw+13; top=y-ph-23
c.setFillColor(teal);c.setFont("Helvetica-Bold",12);c.drawString(x,top,"Interpretation")
bottom=para("LDA-2 scores 49.37% versus 44.98% for PCA-2 (+4.39 percentage points). Digit clusters still overlap in two dimensions. The nonlinear t-SNE visualization illustrates local structure but its axes have no direct linear meaning. Nine dimensions retain more useful class information: LDA-9 is best (90.38%), only 0.63 points above PCA-9.",x,top-12,pw,10.2,14)
y=min(bottom,y-2*ph-12)-22
y=section("Limitations","One fixed split and one k value were used; uncertainty across splits was not measured. Writer IDs are unavailable, so handwriting from one person may appear in both sets. LDA requires class labels; t-SNE is sensitive to hyperparameters and is not an out-of-sample classifier here.",y)
c.setFillColor(teal);c.setFont("Helvetica-Bold",12);c.drawString(M,y,"Sources and AI disclosure")
y=para("UCI Machine Learning Repository, Semeion Handwritten Digit (1998), <link href='https://doi.org/10.24432/C5SC8V' color='#217E80'>doi:10.24432/C5SC8V</link> (CC BY 4.0). <link href='https://scikit-learn.org/stable/' color='#217E80'>scikit-learn documentation</link>; Matplotlib documentation. ChatGPT assisted with implementation, evaluation, plots and writing. Reported measurements were obtained by running the code on the original dataset.",M,y-10,W-2*M,9.5,13)
assert y>43,y
footer();c.save()
