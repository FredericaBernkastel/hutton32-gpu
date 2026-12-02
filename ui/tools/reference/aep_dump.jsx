// Dump an After Effects project as data, one composition a line: its layers, their kinds and times, and every
// property that carries style (shape geometry, fills, strokes, text documents, effects, transforms), with
// keyframes and their easing. The project is opened and closed without saving; one file is written.
//
//   set GHL_AEP=C:\path\to\project.aep
//   set GHL_AEP_OUT=C:\path\to\dump.jsonl
//   "C:\Program Files\Adobe\Adobe After Effects 2025\Support Files\AfterFX.com" -noui -m -r aep_dump.jsx
//
// After Effects must allow scripts to write files (Preferences, Scripting & Expressions). One instance at a
// time: each takes 2 to 4 GB.
(function () {
    app.beginSuppressDialogs();
    var SRC = $.getenv("GHL_AEP");
    var OUT = $.getenv("GHL_AEP_OUT");
    var LOG = OUT + ".log";

    function esc(s) {
        s = String(s);
        var out = '"', i, c, code, h;
        for (i = 0; i < s.length; i++) {
            c = s.charAt(i);
            code = s.charCodeAt(i);
            if (c == '"') { out += '\\"'; }
            else if (c == '\\') { out += '\\\\'; }
            else if (code == 10) { out += '\\n'; }
            else if (code == 13) { out += '\\r'; }
            else if (code == 9) { out += '\\t'; }
            else if (code < 32 || code > 126) { h = code.toString(16); while (h.length < 4) { h = '0' + h; } out += '\\u' + h; }
            else { out += c; }
        }
        return out + '"';
    }
    function num(n) {
        if (typeof n != 'number' || isNaN(n) || !isFinite(n)) { return 'null'; }
        return String(Math.round(n * 1000) / 1000);
    }
    function doc(d) {
        var o = [], f;
        function put(k, fn) { try { var v = fn(); if (v !== undefined && v !== null) { o.push(esc(k) + ':' + ser(v)); } } catch (e) { } }
        put("text", function () { return String(d.text).substring(0, 160); });
        put("font", function () { return d.font; });
        put("family", function () { return d.fontFamily; });
        put("style", function () { return d.fontStyle; });
        put("size", function () { return d.fontSize; });
        put("fill", function () { return d.applyFill ? d.fillColor : null; });
        put("stroke", function () { return d.applyStroke ? d.strokeColor : null; });
        put("strokeW", function () { return d.applyStroke ? d.strokeWidth : null; });
        put("tracking", function () { return d.tracking; });
        put("leading", function () { return d.leading; });
        put("just", function () { return Number(d.justification); });
        put("caps", function () { return d.allCaps; });
        put("smallcaps", function () { return d.smallCaps; });
        put("box", function () { return d.boxText ? d.boxTextSize : null; });
        put("hscale", function () { return d.horizontalScale; });
        put("vscale", function () { return d.verticalScale; });
        return '{' + o.join(',') + '}';
    }
    function ser(v) {
        var a, i;
        if (v === null || v === undefined) { return 'null'; }
        if (typeof v == 'number') { return num(v); }
        if (typeof v == 'boolean') { return v ? 'true' : 'false'; }
        if (typeof v == 'string') { return esc(v); }
        if (v instanceof Array) { a = []; for (i = 0; i < v.length; i++) { a.push(ser(v[i])); } return '[' + a.join(',') + ']'; }
        if (v instanceof Shape) { return '{"closed":' + ser(v.closed) + ',"v":' + ser(v.vertices) + ',"i":' + ser(v.inTangents) + ',"o":' + ser(v.outTangents) + '}'; }
        if (v instanceof TextDocument) { return doc(v); }
        return 'null';
    }
    var SKIP = {
        "ADBE Layer Styles": 1, "ADBE Material Options Group": 1, "ADBE Audio Group": 1, "ADBE Extrsn Options Group": 1,
        "ADBE Plane Options Group": 1, "ADBE Source Options Group": 1, "ADBE Marker": 1, "ADBE MTrackers": 1, "ADBE Data Group": 1,
        "ADBE Layer Overrides": 1, "ADBE Text Path Options": 1, "ADBE Text More Options": 1, "ADBE Layer Sets": 1
    };
    var KEEP = {
        "ADBE Vector Stroke Width": 1, "ADBE Vector Stroke Color": 1, "ADBE Vector Fill Color": 1, "ADBE Vector Rect Size": 1,
        "ADBE Vector Ellipse Size": 1, "ADBE Vector Shape": 1, "ADBE Text Document": 1, "ADBE Opacity": 1, "ADBE Position": 1,
        "ADBE Scale": 1, "ADBE Anchor Point": 1, "ADBE Rotate Z": 1, "ADBE Vector Stroke Opacity": 1, "ADBE Vector Fill Opacity": 1,
        "ADBE Vector Rect Roundness": 1, "ADBE Vector Rect Position": 1, "ADBE Vector Ellipse Position": 1, "ADBE Vector Position": 1,
        "ADBE Vector Scale": 1, "ADBE Vector Rotation": 1, "ADBE Vector Group Opacity": 1, "ADBE Vector Anchor": 1
    };
    function ease(e) {
        var a = [], i;
        try { for (i = 0; i < e.length; i++) { a.push('[' + num(e[i].speed) + ',' + num(e[i].influence) + ']'); } } catch (x) { }
        return '[' + a.join(',') + ']';
    }
    function leaf(p) {
        var t = p.propertyValueType, o, val = null, keys, k, n, mod = false;
        if (t == PropertyValueType.NO_VALUE || t == PropertyValueType.CUSTOM_VALUE) { return null; }
        try { mod = p.isModified; } catch (e) { }
        if (!mod && p.numKeys == 0 && !KEEP[p.matchName]) { return null; }
        try { val = p.value; } catch (e2) { }
        o = '{"m":' + esc(p.matchName) + ',"v":' + ser(val);
        n = p.numKeys;
        if (n > 0) {
            keys = [];
            for (k = 1; k <= n && k <= 24; k++) {
                try {
                    keys.push('{"t":' + num(p.keyTime(k)) + ',"v":' + ser(p.keyValue(k)) + ',"ii":' + Number(p.keyInInterpolationType(k)) + ',"oi":' + Number(p.keyOutInterpolationType(k)) +
                        ',"ie":' + ease(p.keyInTemporalEase(k)) + ',"oe":' + ease(p.keyOutTemporalEase(k)) + '}');
                } catch (e3) { }
            }
            o += ',"nk":' + n + ',"k":[' + keys.join(',') + ']';
        }
        try { if (p.expressionEnabled && p.expression) { o += ',"x":' + esc(String(p.expression).substring(0, 300)); } } catch (e4) { }
        return o + '}';
    }
    function walk(p, depth) {
        var kids = [], i, c, s, o;
        if (p.propertyType == PropertyType.PROPERTY) { return leaf(p); }
        for (i = 1; i <= p.numProperties; i++) {
            c = p.property(i);
            if (SKIP[c.matchName]) { continue; }
            try { if (c.propertyType != PropertyType.PROPERTY && c.canSetEnabled && !c.enabled && c.matchName != "ADBE Vector Group") { continue; } } catch (e) { }
            s = walk(c, depth + 1);
            if (s) { kids.push(s); }
        }
        if (!kids.length) { return null; }
        o = '{"m":' + esc(p.matchName);
        if (p.propertyType == PropertyType.INDEXED_GROUP || depth > 1) { o += ',"n":' + esc(p.name); }
        return o + ',"c":[' + kids.join(',') + ']}';
    }
    function kind(l) {
        if (l instanceof ShapeLayer) { return "shape"; }
        if (l instanceof TextLayer) { return "text"; }
        if (l instanceof CameraLayer) { return "camera"; }
        if (l instanceof LightLayer) { return "light"; }
        if (l.nullLayer) { return "null"; }
        try {
            if (l.source instanceof CompItem) { return "comp"; }
            if (l.source.mainSource instanceof SolidSource) { return "solid"; }
            if (l.source.mainSource instanceof FileSource) { return "file"; }
        } catch (e) { }
        return "av";
    }
    function folderOf(it) {
        var p = [], f = it.parentFolder;
        while (f && f != app.project.rootFolder) { p.unshift(f.name); f = f.parentFolder; }
        return p.join(" / ");
    }

    app.open(new File(SRC));
    var out = new File(OUT);
    out.encoding = "UTF-8";
    out.lineFeed = "Unix";
    if (!out.open("w")) { app.quit(); return; }
    var log = new File(LOG);
    log.open("w");
    var i, j, it, l, parts, lay, src, t0 = new Date().getTime();
    for (i = 1; i <= app.project.numItems; i++) {
        it = app.project.item(i);
        if (!(it instanceof CompItem)) { continue; }
        parts = [];
        for (j = 1; j <= it.numLayers; j++) {
            l = it.layer(j);
            lay = '{"i":' + j + ',"n":' + esc(l.name) + ',"t":' + esc(kind(l)) + ',"in":' + num(l.inPoint) + ',"out":' + num(l.outPoint) + ',"st":' + num(l.startTime) + ',"en":' + ser(l.enabled);
            try { lay += ',"bm":' + Number(l.blendingMode); } catch (e1) { }
            try { lay += ',"3d":' + ser(l.threeDLayer) + ',"adj":' + ser(l.adjustmentLayer); } catch (e2) { }
            try { if (l.parent) { lay += ',"par":' + l.parent.index; } } catch (e3) { }
            try { if (l.hasTrackMatte || l.isTrackMatte) { lay += ',"matte":' + Number(l.trackMatteType); } } catch (e4) { }
            try {
                src = l.source;
                if (src) {
                    lay += ',"src":' + esc(src.name) + ',"sw":' + num(src.width) + ',"sh":' + num(src.height);
                    if (src.mainSource instanceof SolidSource) { lay += ',"solid":' + ser(src.mainSource.color); }
                }
            } catch (e5) { }
            try { lay += ',"p":' + (walk(l, 0) || 'null'); } catch (e6) { lay += ',"err":' + esc(e6.toString()); }
            parts.push(lay + '}');
        }
        out.writeln('{"name":' + esc(it.name) + ',"folder":' + esc(folderOf(it)) + ',"w":' + it.width + ',"h":' + it.height + ',"dur":' + num(it.duration) + ',"fps":' + num(it.frameRate) +
            ',"bg":' + ser(it.bgColor) + ',"layers":[' + parts.join(',') + ']}');
        log.writeln(it.name + "\t" + it.numLayers + "\t" + Math.round((new Date().getTime() - t0) / 1000) + " s");
    }
    out.close();
    log.writeln("DONE");
    log.close();
    app.project.close(CloseOptions.DO_NOT_SAVE_CHANGES);
    app.endSuppressDialogs(false);
    app.quit();
})();
