"""Convert SUSU's public built-in routes to APbetterMap v2 presets.

Only the Python standard library is required. Use --input-dir for an offline
snapshot containing matching map.json and routes.json. This imports the route
tab's built-ins, not user routes or the explore tab's ride planner.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen


BASE = "https://lsxy.ffsusu.com/"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"
SCENES = {"100": "xysg", "101": "fls", "200": "xll"}
NAMES = {"chest": "每日随机宝箱路线", "egg": "奇波蛋路线", "eggThief": "每日偷蛋路线"}
PALETTE = ("#7fb8ff", "#4f5fd6", "#b28cff", "#b548c4", "#ff8fb4", "#d13c46",
           "#ff9a5c", "#b8871a", "#ffd95c", "#9cb52c", "#7fd98a", "#2c9478",
           "#6fd8e8", "#268ba0")


def table_rows(table):
    """Decode the site's $col/c tables, including named delta columns ($d)."""
    columns, values = table["$col"], table["c"]
    if len(columns) != len(values) or len(set(columns)) != len(columns):
        raise ValueError("Invalid column table")
    size = len(values[0]) if values else 0
    if any(len(column) != size for column in values):
        raise ValueError("Unequal column lengths")
    decoded = [list(column) for column in values]
    for name in table.get("$d", []):
        if name not in columns:
            raise ValueError(f"Unknown delta column: {name}")
        column = decoded[columns.index(name)]
        for i in range(1, size):
            column[i] += column[i - 1]
    return [dict(zip(columns, row)) for row in zip(*decoded)]


def segment_color(index):
    n = len(PALETTE)
    k = index % n
    return PALETTE[2 * k if k < (n + 1) // 2 else n - 1 - 2 * (k - (n + 1) // 2)]


def project(frame, wx, wz):
    """Project world X/Z into SUSU image pixels (top-left origin)."""
    width, height = frame["mapSize"]
    scale = width / frame["sceneSize"][0]
    angle = math.radians(frame.get("mapRotation", 0))
    dx, dz = wx - frame["mapOffset"][0], wz - frame["mapOffset"][1]
    c, s = math.cos(angle), math.sin(angle)
    return [width / 2 + scale * (dx * c + dz * s),
            height / 2 - scale * (-dx * s + dz * c)]


class SourceMap:
    def __init__(self, doc):
        if doc.get("format") != "apmap/3":
            raise ValueError("Unsupported SUSU map format")
        self.areas = {str(a["id"]): a for a in doc["map"]["areas"]}
        self.frames = {str(s["id"]): s["canvas"] for s in doc["map"]["scenes"]}
        entities = table_rows(doc["entities"])
        extras = {kind: {r["e"]: r for r in table_rows(value)}
                  for kind, value in doc["entityExtra"].items()}
        self.rows = {}
        for family, table in doc["spots"].items():
            for spot in table_rows(table):
                entity_index = spot["e"]
                if type(entity_index) is not int or not 0 <= entity_index < len(entities):
                    raise ValueError("Invalid entity reference")
                entity = entities[entity_index]
                scene = spot.get("scene")
                if scene is None:
                    scene = self.areas[str(spot["area"])]["sceneId"]
                row = dict(spot, scene=str(scene), family=family, name=entity["name"])
                if family in ("exploreChallenge", "kiboPuzzle"):
                    row["end"] = extras.get(entity["kind"], {}).get(entity_index, {}).get("end")
                if row["sid"] in self.rows:
                    raise ValueError(f"Duplicate sid: {row['sid']}")
                self.rows[row["sid"]] = row

    def row(self, sid, scene):
        if sid not in self.rows:
            raise ValueError(f"Missing point: {sid}")
        row = self.rows[sid]
        if row["scene"] != scene:
            raise ValueError(f"Cross-scene point: {sid}")
        return row

    def xy(self, row, *, endpoint=False):
        frame = self.frames[row["scene"]]
        if endpoint:
            delta = row["end"]
            if not isinstance(delta, list) or len(delta) < 3:
                raise ValueError(f"Invalid challenge endpoint: {row['sid']}")
            xy = project(frame, row["wx"] + delta[0], row["wz"] + delta[2])
        elif row.get("x") is not None and row.get("y") is not None:
            xy = [row["x"], row["y"]]
        else:
            xy = project(frame, row["wx"], row["wz"])
        # APbetterMap embeds the 2048px village map in an 8192px canvas.
        expected_size = [2048, 2048] if row["scene"] == "200" else [8192, 8192]
        if frame["mapSize"] != expected_size:
            raise ValueError(f"Changed source canvas: {row['scene']}")
        offset = 3072 if row["scene"] == "200" else 0
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in xy):
            raise ValueError(f"Invalid coordinates: {row['sid']}")
        result = [round(math.floor(v * 100 + .5) / 100 + offset, 2) for v in xy]
        if any(not 0 <= v <= 8192 for v in result):
            raise ValueError(f"Out-of-bounds point: {row['sid']}")
        return result


def route_specs(routes, source):
    for scene, content in routes["scenes"].items():
        if scene not in SCENES:
            raise ValueError(f"Unmapped route scene: {scene}")
        region = SCENES[scene]
        for route_id, segments in content.get("all", {}).items():
            prefix, route_scene, area = route_id.split("/")
            if prefix != "@all" or route_scene != scene:
                raise ValueError(f"Invalid all-collection route id: {route_id}")
            groups = [{"o": pts, "s": start, "v": [None] * (len(pts) - 1)}
                      for pts, start in segments]
            yield scene, f"susu-{region}-all-{area}", "全收集·" + source.areas[area]["name"], groups
        for route in content.get("defaults", []):
            kind, route_scene = route["id"].removeprefix("@").split("/")
            if kind not in NAMES or route_scene != scene:
                raise ValueError(f"Unknown default route: {route['id']}")
            yield scene, f"susu-{region}-{kind}", NAMES[kind], route["segs"]


def convert(map_bytes, routes_bytes):
    """Return {filename: preset} plus an audit summary; never write on failure."""
    map_hash = hashlib.sha256(map_bytes).hexdigest()
    routes = json.loads(routes_bytes)
    if routes.get("key") != map_hash:
        raise ValueError("map.json and routes.json are from different builds")
    source = SourceMap(json.loads(map_bytes))
    outputs, summary = {}, []
    for scene, route_id, name, groups in route_specs(routes, source):
        strokes, starts = [], []
        target_count = endpoint_count = 0
        for group_index, group in enumerate(groups):
            order, via = group["o"], group["v"]
            if not order or len(via) != len(order) - 1:
                raise ValueError(f"Invalid route legs: {route_id}")
            points = []

            def finish():
                if not 2 <= len(points) <= 3000:
                    raise ValueError(f"Unsupported stroke length in {route_id}: {len(points)}")
                index = len(strokes) + 1
                strokes.append({"id": f"{route_id}-{index:03d}",
                                "color": segment_color(group_index), "label": str(index),
                                "points": list(points)})

            for index, sid in enumerate(order):
                start = group.get("s") if index == 0 else via[index - 1]
                if start:
                    if points:
                        finish()
                        points = []
                    transfer = source.row(start, scene)
                    points.append(source.xy(transfer))
                    if transfer["name"] not in starts:
                        starts.append(transfer["name"])
                row = source.row(sid, scene)
                points.append(source.xy(row))
                target_count += 1
                if row.get("end") is not None:
                    points.append(source.xy(row, endpoint=True))
                    endpoint_count += 1
            finish()
        if not 1 <= len(strokes) <= 300 or any(len(s["id"]) > 40 for s in strokes):
            raise ValueError(f"Unsupported route size: {route_id}")
        description = (f"{target_count} 个目标点，{len(strokes)} 段。按素素内置顺序连接，"
                       "传送处另起一段，包含挑战终点。")
        if starts:
            description += "传送起点：" + "、".join(starts) + "。"
        if route_id.endswith("-chest"):
            description += "每日随机宝箱为刷新候选点，并非每天全部出现。"
        description += (f"来源：素素地图（{BASE}）；© 素素地图及相关权利人。"
                        f"CC BY-NC 4.0：{LICENSE_URL}；仅限非商业使用。"
                        "已转换格式和坐标，挑战入口至终点由虚线改为实线。"
                        "资料按原样提供，不保证准确或完整；不代表原作者或游戏官方认可。"
                        "游戏原文等第三方内容的权利不因本次转换而改变。"
                        "再传播须保留来源、版权、许可、免责说明、原页面链接和修改说明。")
        if len(description) > 1000:
            raise ValueError(f"Description exceeds v2 limit: {route_id}")
        payload = dict(app="APbetterMap", kind="route", version=2, region=SCENES[scene],
                       name=name, author="素素地图", source=BASE,
                       description=description, strokes=strokes)
        filename = route_id + ".apbroute.json"
        if filename in outputs:
            raise ValueError(f"Duplicate route: {route_id}")
        outputs[filename] = payload
        summary.append(dict(id=route_id, name=name, region=SCENES[scene], targets=target_count,
                            strokes=len(strokes), endpoints=endpoint_count))
    if not outputs:
        raise ValueError("No built-in routes found")
    return outputs, dict(map_sha256=map_hash, routes_sha256=hashlib.sha256(routes_bytes).hexdigest(),
                         routes=summary)


def notice(audit):
    return f"""# 素素地图路线素材说明

本目录 susu-*.apbroute.json 的路线编排和点位资料来源为「素素地图」。
© 素素地图及相关权利人。原页面：{BASE}
数据：{BASE}data/map.json 与 {BASE}data/routes.json。

## 原站声明

以下摘自原页面「关于」的版权声明与许可协议：

> 网站中出现的公司名称、商标及相关产品，均归其各自权利人所有，本网站引用仅作识别之用。
>
> 网站内所使用的游戏图片、动画、音频及原文文本，其版权均属于上海蛮啾网络科技有限公司，引用仅为更好呈现游戏资料。
>
> 除非另有特别说明，本站其余内容均采用知识共享署名-非商业性使用 4.0 国际许可协议（CC BY-NC 4.0）授权。
>
> 任何转载、公开、复制、发行或再传播本站内容的行为，均需注明来源为「素素地图」并附上版权标识、许可协议标识、免责说明，以及指向原页面的链接；未经许可，不得将本站内容或衍生作品用于任何商业用途。

许可说明：{LICENSE_URL}
许可全文：https://creativecommons.org/licenses/by-nc/4.0/legalcode.zh-hans

## 本副本的修改与适用范围

本副本由 tools/fetch_susu_routes.py 转换，包含 {len(audit['routes'])} 条内置路线。
修改：转换格式和坐标，保留目标顺序、分段颜色和传送起点；
挑战入口至终点的原站虚线在 v2 中显示为实线。
本副本按上述 CC BY-NC 4.0 条件提供；满足其条件的非商业复制、改编和再传播是允许的。
这些素材不适用项目其他内容的「请勿二次分发」表述，也不因进入公开代码仓库而获得商业使用许可。
涉及游戏原文、商标等第三方内容的权利，仍按原权利人的规定处理，不能据此认定获得其授权。
资料按原样提供，不保证准确、完整或适用于当前游戏版本；适用许可全文第 5 节的免责声明。
本项目与素素地图及游戏权利人无关联，本副本不表示其对项目的认可或背书。
再传播时须保留来源、版权、许可、免责声明、原页面链接并说明所作修改。

- map.json SHA-256: {audit['map_sha256']}
- routes.json SHA-256: {audit['routes_sha256']}
"""


def write_outputs(output_dir, outputs, audit):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {name: json.dumps(data, ensure_ascii=False, indent=2) + "\n"
             for name, data in outputs.items()}
    files["SUSU-NOTICE.md"] = notice(audit)
    # Finish conversion and staging before replacing existing files. Atomic per
    # file, not across the whole directory; rerun after an interrupted commit.
    with tempfile.TemporaryDirectory(prefix=".susu-", dir=output_dir) as temporary:
        stage = Path(temporary).resolve()
        if stage.parent != output_dir:
            raise ValueError("Staging directory escaped output directory")
        for name, text in files.items():
            if Path(name).name != name:
                raise ValueError("Invalid output filename")
            (stage / name).write_text(text, encoding="utf-8", newline="\n")
        for name in files:
            (stage / name).replace(output_dir / name)


def read_source(name, input_dir):
    if input_dir:
        return (input_dir / name).read_bytes()
    request = Request(BASE + "data/" + name, headers={"User-Agent": "APbetterMap-route-importer"})
    with urlopen(request, timeout=30) as response:
        data = response.read(16 * 1024 * 1024 + 1)
    if len(data) > 16 * 1024 * 1024:
        raise ValueError(f"Source file too large: {name}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "assets" / "routes")
    args = parser.parse_args()
    outputs, audit = convert(read_source("map.json", args.input_dir), read_source("routes.json", args.input_dir))
    write_outputs(args.output_dir, outputs, audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
