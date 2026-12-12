"""Tiny helper to emit draw.io (mxGraph) XML with several pages."""
from xml.sax.saxutils import escape

FONT = "fontFamily=Helvetica;"

# palette (draw.io default "paper" colours)
C = {
    "input":  ("#f5f5f5", "#666666"),
    "conv":   ("#dae8fc", "#6c8ebf"),
    "dw":     ("#d5e8d4", "#82b366"),
    "attn":   ("#ffe6cc", "#d79b00"),
    "pool":   ("#e1d5e7", "#9673a6"),
    "head":   ("#f8cecc", "#b85450"),
    "data":   ("#fff2cc", "#d6b656"),
    "op":     ("#ffffff", "#333333"),
    "group":  ("#fafafa", "#999999"),
    "ema":    ("#e6d0de", "#996185"),
}


class Page:
    def __init__(self, name):
        self.name = name
        self.cells = []
        self.n = 2

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def box(self, x, y, w, h, label, kind="conv", style="", fs=11, bold=False,
            rounded=True, dashed=False):
        fill, stroke = C[kind]
        st = (f"rounded={1 if rounded else 0};arcSize=12;whiteSpace=wrap;html=1;"
              f"fillColor={fill};strokeColor={stroke};fontSize={fs};{FONT}"
              f"fontStyle={1 if bold else 0};strokeWidth=1.3;"
              + ("dashed=1;dashPattern=6 3;" if dashed else "") + style)
        i = self._id()
        self.cells.append(
            f'<mxCell id="{i}" value="{escape(label, {chr(34): "&quot;"})}" style="{st}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return i

    def shape(self, x, y, w, h, label, shape, kind="op", fs=11, style=""):
        fill, stroke = C[kind]
        st = (f"shape={shape};whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
              f"fontSize={fs};{FONT}strokeWidth=1.3;" + style)
        i = self._id()
        self.cells.append(
            f'<mxCell id="{i}" value="{escape(label, {chr(34): "&quot;"})}" style="{st}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return i

    def ellipse(self, x, y, d, label, kind="op", fs=14):
        fill, stroke = C[kind]
        st = (f"ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor={fill};strokeColor={stroke};"
              f"fontSize={fs};{FONT}fontStyle=1;strokeWidth=1.3;")
        i = self._id()
        self.cells.append(
            f'<mxCell id="{i}" value="{escape(label)}" style="{st}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{d}" height="{d}" as="geometry"/></mxCell>')
        return i

    def text(self, x, y, w, h, label, fs=10, align="center", color="#333333",
             italic=False, bold=False, valign="middle"):
        fsty = (1 if bold else 0) + (2 if italic else 0)
        st = (f"text;html=1;strokeColor=none;fillColor=none;align={align};verticalAlign={valign};"
              f"whiteSpace=wrap;fontSize={fs};fontColor={color};{FONT}fontStyle={fsty};")
        i = self._id()
        self.cells.append(
            f'<mxCell id="{i}" value="{escape(label, {chr(34): "&quot;"})}" style="{st}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return i

    def group(self, x, y, w, h, label, kind="group", fs=11, dashed=True, align="left"):
        fill, stroke = C[kind]
        st = (f"rounded=1;arcSize=4;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
              f"{FONT}fontSize={fs};fontStyle=1;verticalAlign=top;align={align};spacingLeft=8;spacingTop=2;"
              + ("dashed=1;dashPattern=8 4;" if dashed else "") + "strokeWidth=1.2;")
        i = self._id()
        self.cells.insert(0,
            f'<mxCell id="{i}" value="{escape(label)}" style="{st}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return i

    def edge(self, s, t, label="", style="", dashed=False, exit=None, entry=None,
             points=None, fs=10, color="#333333", end="block"):
        st = (f"edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow={end};endFill=1;"
              f"strokeWidth=1.3;strokeColor={color};fontSize={fs};{FONT}"
              f"labelBackgroundColor=#ffffff;"
              + ("dashed=1;" if dashed else "") + style)
        if exit:
            st += f"exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;"
        if entry:
            st += f"entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;"
        i = self._id()
        pts = ""
        if points:
            pts = '<Array as="points">' + "".join(
                f'<mxPoint x="{px}" y="{py}"/>' for px, py in points) + "</Array>"
        self.cells.append(
            f'<mxCell id="{i}" value="{escape(label)}" style="{st}" edge="1" parent="1" source="{s}" target="{t}">'
            f'<mxGeometry relative="1" as="geometry">{pts}</mxGeometry></mxCell>')
        return i

    def xml(self):
        body = "".join(self.cells)
        return (f'<diagram name="{escape(self.name)}" id="{self.name}"><mxGraphModel dx="1200" dy="800" '
                f'grid="1" gridSize="10" guides="1" page="0" math="0" shadow="0">'
                f'<root><mxCell id="0"/><mxCell id="1" parent="0"/>{body}</root></mxGraphModel></diagram>')


def save(pages, path):
    with open(path, "w") as f:
        f.write('<mxfile host="drawio" type="device">' + "".join(p.xml() for p in pages) + "</mxfile>")
