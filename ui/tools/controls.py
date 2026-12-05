"""The kit's controls: the pieces a person sets a value with, in the kit's measures and light.

ui/tools/kit.py takes from here the controls' CSS, their specimens on the kit's page and their rows in the kit's section
of ui/spec.html; ui/tools/mock_settings.py draws the settings window with them.

The kit had no controls for regular input until the settings window was drawn. They are cut from the field
(23 high, a fill at 15 %, one corner cut) and keep its three rules: what is on, or chosen, is a warm fill; the
keyboard's focus is the focus colour's hairline and nothing else is in that colour; a thing found by a search is
teal, the cool accent the look gives small marks. The program will build them from egui_component (MIT, the
egui 0.37 release 0.4.0), restyled to these measures and carried to the set shadcn/ui has; MAP below says, for each
of shadcn/ui's components, where it starts and what it is here.
"""

# ---- the controls' rules, written into kit.css and into the specification's copy of it ------------------------------
CSS = r'''
/* ---- controls: what a person sets a value with. Cut from the field: 23 high, a fill at 15 %, one corner cut. On, or
   chosen, is a warm fill; the keyboard's focus is its hairline (.k-focus) and nothing else wears that colour; what a
   search found is teal (.k-hl), the cool accent the look gives small marks. A value changed from the one the program
   ships has a warm mark (.k-mod) and its shipped value beside it (.k-reset) ------------------------------------------------ */
.k-input{position:relative;display:flex;align-items:center;gap:8px;box-sizing:border-box;min-width:0;height:var(--k-field);padding:0 10px;--ctr:6px;
  background:color-mix(in srgb,var(--k-chrome) var(--k-s3),transparent);clip-path:polygon(0 0,calc(100% - var(--ctr)) 0,100% var(--ctr),100% 100%,0 100%);
  font:500 var(--k-t-body)/1 var(--c-font);color:var(--c-ink)}
.k-input>.k-icon{width:14px;height:14px;flex:none;color:var(--c-ink3)}
.k-input>span{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.k-input>span:empty::before{content:attr(data-hint);color:var(--c-ink3)}
.k-input>small{flex:none;font:600 var(--k-t-cap)/1 var(--c-font);color:var(--c-ink3);white-space:nowrap;font-variant-numeric:tabular-nums}
.k-input>.k-key{flex:none;font-size:var(--k-t-cap)}
.k-input.is-caret>span::after{content:"";display:inline-block;width:1px;height:1.15em;margin-left:1px;vertical-align:-.2em;background:var(--c-accent)}
.k-input.k-large{height:32px;padding:0 12px;--ctr:8px;font-size:var(--k-t-label)} .k-input.k-large>.k-icon{width:16px;height:16px}
.k-input.is-mono>span{font:400 11.5px/1 var(--c-mono);color:var(--c-holo2)}
.k-input.is-wrong{box-shadow:inset 3px 0 0 var(--c-warn)}
.k-input.is-off{background:color-mix(in srgb,var(--k-chrome) var(--k-s1),transparent);color:var(--c-ink3)}
/* a small square button inside a field: clear it, step through what it found */
.k-input>i:not(.k-key){display:grid;place-items:center;flex:none;width:18px;height:18px;margin-right:-4px;color:var(--c-ink2);background:color-mix(in srgb,var(--k-chrome) var(--k-s2),transparent)}
.k-input>i:not(.k-key)>.k-icon{width:12px;height:12px}
.k-input>i.is-up::before,.k-input>i.is-down::before{content:"";border:4px solid transparent}
.k-input>i.is-up::before{border-bottom-color:currentColor;translate:0 -2px} .k-input>i.is-down::before{border-top-color:currentColor;translate:0 2px}

/* a switch: on is a warm track with the dark slab at its end */
.k-switch{position:relative;display:inline-block;flex:none;width:34px;height:16px;--ctr:5px;vertical-align:middle;
  background:color-mix(in srgb,var(--k-chrome) var(--k-s4),transparent);clip-path:polygon(0 0,calc(100% - var(--ctr)) 0,100% var(--ctr),100% 100%,0 100%)}
.k-switch::after{content:"";position:absolute;top:3px;left:3px;width:12px;height:10px;background:var(--c-ink3);transition:left var(--k-step) var(--k-ease)}
.k-switch.is-on{background:var(--c-hot)} .k-switch.is-on::after{left:19px;background:var(--c-bg)}
.k-switch.is-off{opacity:.4}
/* a check: a square of 14; on, a warm square with a dark tick; some of a group on, a warm bar */
.k-check{position:relative;display:inline-grid;place-items:center;flex:none;box-sizing:border-box;width:14px;height:14px;vertical-align:middle;
  border:1px solid var(--k-chrome2);background:color-mix(in srgb,var(--k-chrome) var(--k-s2),transparent)}
.k-check.is-on{border-color:var(--c-hot);background:var(--c-hot)}
.k-check.is-on::after{content:"";width:7px;height:3.5px;border:solid var(--c-bg);border-width:0 0 1.5px 1.5px;rotate:-45deg;translate:0 -1px}
.k-check.is-some::after{content:"";width:8px;height:2px;background:var(--c-hot)}
/* a slider: the progress bar's ticks, the stretch to the value pale, the value a glowing post; a small mark over the
   track where the program ships it (--s), a figure with its unit beside it */
.k-slider{position:relative;display:block;flex:1;min-width:120px;height:18px;--v:50%}
.k-slider::before,.k-slider>i{content:"";position:absolute;left:0;top:6px;height:6px;background:repeating-linear-gradient(90deg,var(--t,color-mix(in srgb,var(--k-chrome2) 45%,transparent)) 0 1.4px,transparent 1.4px 5.8px)}
.k-slider::before{right:0} .k-slider>i{width:var(--v);--t:var(--c-holo2)}
.k-slider>b{position:absolute;left:var(--v);top:0;width:3px;height:18px;translate:-1.5px 0;background:var(--c-glow)}
.k-slider>u{position:absolute;left:var(--s);top:-5px;width:7px;height:5px;translate:-3.5px 0;background:var(--c-ink3);clip-path:polygon(0 0,100% 0,50% 100%)}
.k-slider.is-mod>b{background:var(--c-hot)}
.k-slider.is-off{opacity:.4}
/* a figure: the number, its unit, two small steps at its end */
.k-number{display:inline-flex;align-items:stretch;flex:none;height:var(--k-field);--ctr:6px;background:color-mix(in srgb,var(--k-chrome) var(--k-s3),transparent);
  clip-path:polygon(0 0,calc(100% - var(--ctr)) 0,100% var(--ctr),100% 100%,0 100%);font:600 var(--k-t-body)/1 var(--c-font);color:var(--c-ink);font-variant-numeric:tabular-nums}
.k-number>b{display:flex;align-items:center;justify-content:flex-end;min-width:4ch;padding:0 4px 0 10px;font-weight:600}
.k-number>small{display:flex;align-items:center;padding:0 8px 0 0;font:500 var(--k-t-body)/1 var(--c-font);color:var(--c-ink3)}
.k-number>i{display:grid;grid-template-rows:1fr 1fr;width:14px;border-left:1px solid color-mix(in srgb,var(--k-chrome2) 35%,transparent)}
.k-number>i::before,.k-number>i::after{content:"";justify-self:center;align-self:center;border:3.5px solid transparent}
.k-number>i::before{border-bottom-color:var(--c-ink3);translate:0 -1px} .k-number>i::after{border-top-color:var(--c-ink3);translate:0 1px}
.k-number.is-mod>b{color:var(--c-hot)}
/* a choice of one among many: closed, a field with its arrow; open, the list under it */
.k-select{display:inline-flex;align-items:center;justify-content:space-between;gap:10px;box-sizing:border-box;min-width:150px;height:var(--k-field);padding:0 8px 0 10px;--ctr:6px;
  background:color-mix(in srgb,var(--k-chrome) var(--k-s3),transparent);clip-path:polygon(0 0,calc(100% - var(--ctr)) 0,100% var(--ctr),100% 100%,0 100%);
  font:500 var(--k-t-body)/1 var(--c-font);color:var(--c-ink);white-space:nowrap}
.k-select>.k-icon{width:12px;height:12px;color:var(--c-ink3)}
.k-select.is-mod>span{color:var(--c-hot)}
/* a list that comes up: a select's, a menu's, a combobox's matches, a context menu. The tip's ground, a pale line on top */
.k-list{position:relative;display:grid;min-width:180px;padding:4px 0;background:linear-gradient(color-mix(in srgb,var(--k-chrome) var(--k-s4),transparent) 0 0),var(--c-bg);
  filter:drop-shadow(0 10px 22px #000)}
.k-list::before{content:"";position:absolute;left:0;top:0;right:0;height:1px;background:var(--c-glow)}
.k-list>div{display:grid;grid-template-columns:14px minmax(0,1fr) auto;gap:8px;align-items:center;height:24px;padding:0 12px 0 8px;font:500 var(--k-t-body)/1 var(--c-font);color:var(--c-ink);white-space:nowrap}
.k-list>div.is-on{background:color-mix(in srgb,var(--k-chrome) var(--k-s4),transparent)}
.k-list>div.is-chosen::before{content:"";justify-self:center;width:7px;height:3.5px;border:solid var(--c-hot);border-width:0 0 1.5px 1.5px;rotate:-45deg;translate:0 -1px}
.k-list>div:not(.is-chosen)::before{content:""}
.k-list>div>small{font:600 var(--k-t-cap)/1 var(--c-font);color:var(--c-ink3)}
.k-list>div.is-off{color:var(--c-ink3)}
.k-list>p{margin:6px 12px 3px 30px;font:600 var(--k-t-cap)/1 var(--c-font);letter-spacing:.06em;text-transform:uppercase;color:var(--c-ink3)}
.k-list>hr{height:1px;margin:4px 0;border:0;background:color-mix(in srgb,var(--k-chrome2) 35%,transparent)}
/* a few choices side by side: the chosen one warm */
.k-seg{display:inline-flex;flex:none;gap:2px}
.k-seg>span{display:inline-flex;align-items:center;gap:6px;height:var(--k-field);padding:0 11px;background:color-mix(in srgb,var(--k-chrome) var(--k-s2),transparent);
  font:500 var(--k-t-body)/1 var(--c-font);color:var(--c-ink2);white-space:nowrap}
.k-seg>span:last-child{clip-path:polygon(0 0,calc(100% - 6px) 0,100% 6px,100% 100%,0 100%)}
.k-seg>span.is-on{background:var(--c-hot);color:var(--c-bg);font-weight:600}
.k-seg>span>.k-icon{width:14px;height:14px}
/* buttons: a plate at 30 %; the one action a place asks for is warm (.is-main); quiet, outlined, a warning */
.k-btn{display:inline-flex;align-items:center;justify-content:center;gap:6px;flex:none;box-sizing:border-box;height:28px;padding:0 14px;--ctr:7px;white-space:nowrap;
  background:color-mix(in srgb,var(--k-chrome) var(--k-s4),transparent);clip-path:polygon(0 0,calc(100% - var(--ctr)) 0,100% var(--ctr),100% 100%,0 100%);
  font:600 var(--k-t-body)/1 var(--c-font);color:var(--c-ink)}
.k-btn>.k-icon{width:14px;height:14px}
.k-btn.is-main{background:var(--c-hot);color:var(--c-bg)}
.k-btn.is-quiet{background:none;color:var(--c-ink2)}
.k-btn.is-line{background:none;box-shadow:inset 0 0 0 1px var(--k-chrome2)}
.k-btn.is-warn{background:color-mix(in srgb,var(--c-warn) 22%,transparent);color:var(--c-warn)}
.k-btn.is-off{opacity:.4}
.k-btn.k-small{height:var(--k-field);padding:0 10px;--ctr:6px;font-size:var(--k-t-cap)}
/* a small word on a fill: a count, a kind, a state */
.k-badge{display:inline-flex;align-items:center;gap:4px;flex:none;height:16px;padding:0 6px;font:600 var(--k-t-cap)/1 var(--c-font);letter-spacing:.03em;white-space:nowrap;
  color:var(--c-ink2);background:color-mix(in srgb,var(--k-chrome) var(--k-s3),transparent);font-variant-numeric:tabular-nums}
.k-badge.is-hot{color:var(--c-hot);background:color-mix(in srgb,var(--c-hot) 20%,transparent)}
.k-badge.is-cool{color:var(--c-cool2);background:color-mix(in srgb,var(--c-cool) 18%,transparent)}
.k-badge.is-warn{color:var(--c-warn);background:color-mix(in srgb,var(--c-warn) 18%,transparent)}
/* changed from what the program ships: a warm diamond; the shipped value and the way back to it */
.k-mod{display:inline-block;flex:none;width:7px;height:7px;background:var(--c-hot);clip-path:polygon(50% 0,100% 50%,50% 100%,0 50%)}
.k-reset{display:inline-flex;align-items:center;justify-content:flex-end;gap:8px;flex:none;max-width:100%;font:500 var(--k-t-cap)/1.25 var(--c-font);color:var(--c-ink3);text-align:right}
.k-reset>.k-btn{flex:none}
.k-reset>b{font-weight:600;color:var(--c-ink2)}
.k-reset>.k-btn{height:20px;padding:0 8px;font-size:var(--k-t-cap)}
/* a state of the rule to switch: its colour, its number; chosen, a warm line under it */
.k-chips{display:flex;flex-wrap:wrap;gap:4px}
.k-chip{position:relative;display:inline-flex;align-items:center;gap:5px;flex:none;box-sizing:border-box;width:46px;height:22px;padding:0 6px 0 4px;
  font:600 var(--k-t-cap)/1 var(--c-font);color:var(--c-ink2);background:color-mix(in srgb,var(--k-chrome) var(--k-s2),transparent);font-variant-numeric:tabular-nums}
.k-chip>i{flex:none;width:13px;height:13px;background:var(--st,#000);box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--c-ink) 22%,transparent)}
.k-chip.is-on{color:var(--c-ink);background:color-mix(in srgb,var(--k-chrome) var(--k-s4),transparent)}
.k-chip.is-on::after{content:"";position:absolute;left:4px;right:4px;bottom:0;height:2px;background:var(--c-hot)}
.k-chip:not(.is-on)>i{opacity:.3}
.k-chip.is-off{opacity:.35}
/* where a page is: its groups from the top, the last one where it stands */
.k-crumbs{display:flex;align-items:center;gap:5px;flex-wrap:wrap;font:500 var(--k-t-body)/1 var(--c-font);color:var(--c-ink3)}
.k-crumbs>.k-icon{width:10px;height:10px;color:var(--k-chrome2)}
.k-crumbs>span:last-child{color:var(--c-ink)}
/* a group's head within a page: it folds; a hairline runs from it to the edge */
.k-fold{display:flex;align-items:center;gap:8px;height:30px;font:600 var(--k-t-label)/1 var(--c-font);color:var(--c-glow);white-space:nowrap}
.k-fold>.k-icon{width:12px;height:12px;color:var(--c-ink3)}
.k-fold>small{font:600 var(--k-t-cap)/1 var(--c-font);color:var(--c-ink3)}
.k-fold::after{content:"";flex:1;height:1px;background:color-mix(in srgb,var(--k-chrome2) 30%,transparent)}
/* a setting: its name and what it changes at the left, its control, then its shipped value where it is changed */
.k-set{position:relative;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,var(--ctl-w,340px)) var(--back-w,150px);gap:4px 22px;align-items:center;padding:9px 12px 9px 16px}
.k-set+.k-set{box-shadow:inset 0 1px 0 color-mix(in srgb,var(--k-chrome2) 16%,transparent)}
.k-set>div{min-width:0}
/* (by type, not by place: a callout may stand first in the row) the name: an icon of 16 in its own column, or room for one */
.k-set>div:nth-of-type(1){display:grid;grid-template-columns:16px minmax(0,1fr);column-gap:8px;align-items:baseline}
.k-set>div:nth-of-type(1)>.k-icon{grid-column:1;grid-row:1/span 2;align-self:start;width:16px;height:16px;margin-top:-1px;color:var(--c-holo2)}
.k-set>div:nth-of-type(1)>b{grid-column:2;font:600 var(--k-t-label)/1.15 var(--c-font);color:var(--c-ink)}
.k-set>div:nth-of-type(1)>span{grid-column:2;margin-top:3px;font:500 var(--k-t-body)/1.3 var(--c-font);color:var(--c-ink3)}
.k-set>div:nth-of-type(2){display:flex;align-items:center;gap:10px}
.k-set>div:nth-of-type(3){justify-self:end}
.k-set.is-mod::before{content:"";position:absolute;left:0;top:9px;bottom:9px;width:2px;background:var(--c-hot)}
.k-set.is-hit{background:color-mix(in srgb,var(--c-cool) 7%,transparent)}
.k-set.is-hit::after{content:"";position:absolute;right:0;top:9px;bottom:9px;width:2px;background:var(--c-cool)}
.k-set.is-dim{opacity:.4}
.k-set.is-wide{grid-template-columns:minmax(0,1fr) var(--back-w,150px)} .k-set.is-wide>div:nth-of-type(2){grid-column:1/-1;grid-row:2} .k-set.is-wide>div:nth-of-type(3){grid-column:2;grid-row:1}
/* what a search found, in a name: teal, on a teal ground */
.k-hl{color:var(--c-cool2);background:color-mix(in srgb,var(--c-cool) 18%,transparent);box-shadow:inset 0 -1px 0 var(--c-cool)}
/* a line of words about the place: what the display is, why a thing cannot be set here */
.k-note{position:relative;display:flex;align-items:center;gap:10px;padding:8px 12px 8px calc(var(--k-bar) + 10px);font:500 var(--k-t-body)/1.3 var(--c-font);color:var(--c-ink2);
  background:color-mix(in srgb,var(--k-chrome) var(--k-s1),transparent)}
.k-note::before{content:"";position:absolute;left:0;top:0;bottom:0;width:var(--k-bar);background:var(--bar,var(--k-chrome2))}
.k-note>.k-icon{width:16px;height:16px;flex:none;color:var(--c-holo2)}
.k-note>b{font-weight:600;color:var(--c-ink)}
.k-note.is-warn{--bar:var(--c-warn)}
/* nothing found: what was looked for, and the way out */
.k-empty{display:grid;justify-items:center;gap:8px;padding:28px 16px;text-align:center}
.k-empty>.k-icon{width:40px;height:40px;color:var(--k-chrome2)}
.k-empty>b{font:600 var(--k-t-label)/1.2 var(--c-font);color:var(--c-ink)}
.k-empty>span{font:500 var(--k-t-body)/1.3 var(--c-font);color:var(--c-ink3)}
/* pages of one place: the one shown has a warm line under its name */
.k-tabs{display:flex;gap:20px;box-shadow:inset 0 -1px 0 color-mix(in srgb,var(--k-chrome2) 30%,transparent)}
.k-tabs>span{display:inline-flex;align-items:center;gap:6px;height:30px;font:600 var(--k-t-label)/1 var(--c-font);color:var(--c-ink3);white-space:nowrap}
.k-tabs>span.is-on{color:var(--c-ink);box-shadow:inset 0 -2px 0 var(--c-hot)}
.k-tabs>span>.k-badge{height:14px}
/* where a long thing scrolls: a pale thumb at its right edge, its top and height given */
.k-scroll{position:absolute;right:2px;width:3px;background:color-mix(in srgb,var(--k-chrome2) 55%,transparent);pointer-events:none}
/* the tree, as the settings window has it: a group's count of what a search found, its mark of what is changed */
.k-tree>div>.k-mod{justify-self:end} .k-tree>div>.k-badge{justify-self:end}
.k-tree>div.is-dim>span{color:var(--c-ink3)}
.k-tree>div>i:empty{width:16px}
'''

# ---- shadcn/ui's components, where each starts and what it is in the kit ----------------------------------------------
# (shadcn/ui's name, egui_component's module it starts from or "", the kit's piece, state, what for here)
# state: "kit" a piece of the kit before the controls; "drawn" drawn with the controls; "to draw" not drawn yet;
# "no" not needed here, and why
MAP = (
    ("Accordion", "accordion", ".k-fold", "drawn", "a group of settings that folds"),
    ("Alert dialog", "dialog, modal", "", "to draw", "the questions that cannot wait: a key two actions want, putting every setting back"),
    ("Alert", "", ".k-note", "drawn", "a line about the place: what the display is, why a setting has no effect here"),
    ("Aspect ratio", "", "", "no", "a layout rule, not a control"),
    ("Attachment", "", "", "no", "for chat"),
    ("Avatar", "avatar", "", "no", "the program has no people in it"),
    ("Badge", "", ".k-badge", "drawn", "a count, a kind, a state"),
    ("Breadcrumb", "", ".k-crumbs", "drawn", "where a settings page stands in the tree"),
    ("Bubble", "", "", "no", "for chat"),
    ("Button group", "", ".k-seg", "drawn", "a few choices side by side"),
    ("Button", "button, icon_button", ".k-btn, .k-tool", "drawn", "an action; a tool on the top strip"),
    ("Calendar", "calendar", "", "no", "nothing here is set by date"),
    ("Card", "card", ".k-plate", "kit", "every instrument's ground"),
    ("Carousel", "", "", "no", "nothing is browsed a slide at a time"),
    ("Chart", "", ".k-c-*", "kit", "the visuals' graphs"),
    ("Checkbox", "checkbox", ".k-check", "drawn", "one of several that may all be on"),
    ("Code block", "code", "", "to draw", "a snippet of WGSL, if an overlay of one's own is written so (work overlay-language)"),
    ("Collapsible", "accordion", ".k-fold", "drawn", "the same as the accordion here"),
    ("Combobox", "select, text_edit", ".k-select, .k-list", "to draw", "a choice among many, narrowed by typing: a rule, a pattern folder"),
    ("Command", "", ".k-row.k-act, .k-input", "kit", "the palette"),
    ("Context menu", "menu_button", ".k-list", "drawn", "what a thing offers under the pointer"),
    ("Data table", "", "", "to draw", "the keys: every action, its key and where it means that"),
    ("Date picker", "date_picker", "", "no", "nothing here is set by date"),
    ("Dialog", "dialog, modal", "", "to draw", "the few windows that stand alone: the library, the screensaver's settings"),
    ("Direction", "", "", "no", "the program is written left to right"),
    ("Drawer", "drawer", ".k-grip", "kit", "the drawer of patterns"),
    ("Dropdown menu", "menu_button, icon_menu_button", ".k-list", "drawn", "the menus of the top strip, opened"),
    ("Empty", "", ".k-empty", "drawn", "a search that found nothing"),
    ("Field", "field, form", ".k-set", "drawn", "a setting: its name, what it changes, its control, its shipped value"),
    ("Hover card", "tooltip", ".k-tip", "kit", "the tip under the pointer"),
    ("Input group", "field, text_edit", ".k-input, .k-number", "drawn", "a field with its parts: an icon, a unit, its own small buttons"),
    ("Input OTP", "", "", "no", "the program signs nobody in"),
    ("Input", "text_edit", ".k-input", "drawn", "a name, a path, a search"),
    ("Item", "", ".k-row", "kit", "a row of a list"),
    ("Kbd", "", ".k-key", "kit", "a key between brackets"),
    ("Label", "text", ".k-set", "drawn", "a setting's name"),
    ("Marker", "", "", "no", "for chat"),
    ("Menubar", "navigation", ".k-menu", "kit", "the menus of the top strip"),
    ("Message", "", "", "no", "for chat"),
    ("Message scroller", "", "", "no", "for chat"),
    ("Native select", "select", ".k-select", "drawn", "the same as the select here"),
    ("Navigation menu", "navigation, menu_nav", ".k-menu", "kit", "the menus of the top strip"),
    ("Pagination", "", "", "no", "lists scroll"),
    ("Popover", "tooltip, menu_button", ".k-list, .k-tip", "drawn", "what comes up from a control"),
    ("Progress", "progress", ".k-prog", "kit", "work in flight"),
    ("Questionnaire", "", "", "no", "for chat"),
    ("Radio group", "segmented_control", ".k-radio", "drawn", "one of a few, each with words of its own"),
    ("Resizable", "", ".k-snap", "kit", "panels are sized and snapped"),
    ("Scroll area", "scroll_area", ".k-scroll", "drawn", "a page longer than its panel"),
    ("Select", "select", ".k-select, .k-list", "drawn", "one of many"),
    ("Separator", "separator, divider", ".k-sep", "kit", "between kinds of tools"),
    ("Sheet", "drawer", ".k-plate.k-float", "kit", "a panel over the universe"),
    ("Sidebar", "navigation", ".k-tree", "drawn", "the settings' groups; the drawer of patterns"),
    ("Skeleton", "", "", "to draw", "a visual whose data are on their way"),
    ("Slider", "slider", ".k-slider", "drawn", "an amount in a range, with its figure"),
    ("Sonner", "toast", "", "to draw", "a word that comes and goes: a setting refused, a file saved"),
    ("Spinner", "", ".k-turn", "kit", "a ring that turns"),
    ("Switch", "switch", ".k-switch", "drawn", "on or off, at once"),
    ("Table", "", "", "to draw", "the keys; a visual's numbers"),
    ("Tabs", "segmented_control", ".k-tabs", "drawn", "pages of one place"),
    ("Textarea", "text_edit", "", "to draw", "words of more than a line: an overlay's expression"),
    ("Toast", "toast", "", "to draw", "the same as Sonner here"),
    ("Toggle group", "segmented_control", ".k-seg", "drawn", "a few choices side by side"),
    ("Toggle", "button", ".k-tool.is-on", "kit", "a tool that stays on"),
    ("Tooltip", "tooltip", ".k-tip", "kit", "the tip under the pointer"),
    ("Trace", "", "", "no", "for chat"),
    ("Typography", "text", ".k-label, .k-body, …", "kit", "the kit's scale of type"),
)
# what the kit adds that shadcn/ui has no component for
OURS = (
    ("Figure with its unit", "slider", ".k-number", "drawn", "nits, seconds, a share, with two small steps"),
    ("A state of the rule", "color_picker", ".k-chip", "drawn", "which states glow; a rule's colours"),
    ("Changed, and the way back", "", ".k-mod, .k-reset", "drawn", "a value that is not the shipped one, and the shipped one beside it"),
    ("What a search found", "", ".k-hl", "drawn", "teal: the cool accent of small marks"),
    ("Colour", "color_picker", "", "to draw", "a rule's colours (own.colours)"),
    ("A key, taken", "text_edit", ".k-input", "to draw", "the field that waits for a key to bind (own.keys)"),
)


def counts():
    """How many of shadcn/ui's components are drawn, were pieces before, are to draw, are not needed."""
    out = {}
    for _, _, _, st, _ in MAP:
        out[st] = out.get(st, 0) + 1
    return out


def map_rows():
    """The map as table rows for the specification and the kit's page."""
    names = {"kit": "a piece already", "drawn": "drawn", "to draw": "to draw", "no": "not needed"}

    def cell(cls):
        return ", ".join(f"<code>{c.strip()}</code>" for c in cls.split(",")) if cls else ""

    def row(name, start, cls, st, what):
        mod = ", ".join(f"<code>{m.strip()}</code>" for m in start.split(",")) if start else "—"
        return f'<tr class="m-{st.replace(" ", "-")}"><td>{name}</td><td>{mod}</td><td>{cell(cls)}</td><td>{names[st]}</td><td>{what}</td></tr>'
    return "".join(row(*r) for r in MAP), "".join(row(*r) for r in OURS)


def specimens(ic, pal):
    """The controls on the kit's page: one block, every piece in a state that shows it; `pal` the colours of the
    rule whose states the chips are (Hutton32's)."""
    return (
        '<div style="display:grid;gap:14px;width:520px">'
        f'<div class="k-input k-large is-caret">{ic("list-filter")}<span>glow</span><small>1 of 6</small><i class="is-up"></i><i class="is-down"></i><i>{ic("x")}</i></div>'
        f'<div style="display:flex;gap:10px"><div class="k-input" style="flex:1"><span data-hint="A folder of patterns"></span></div>'
        f'<div class="k-input is-mono" style="flex:1">{ic("folder")}<span>research\\patterns</span></div></div>'
        '<div style="display:flex;align-items:center;gap:14px"><span class="k-switch is-on"></span><span class="k-switch"></span><span class="k-switch is-off"></span>'
        '<span class="k-check is-on"></span><span class="k-check"></span><span class="k-check is-some"></span><span class="k-radio is-on"></span><span class="k-radio"></span></div>'
        '<div style="display:flex;align-items:center;gap:12px"><span class="k-slider is-mod" style="--v:50%;--s:62.5%"><i></i><b></b><u></u></span>'
        '<span class="k-number is-mod"><b>240</b><small>nits</small><i></i></span></div>'
        f'<div style="display:flex;align-items:flex-start;gap:12px"><div style="display:grid;gap:4px"><span class="k-select"><span>by kind</span>{ic("chevron-down")}</span>'
        '<div class="k-list" style="min-width:150px"><div class="is-chosen is-on"><span>by kind</span></div><div><span>by depth</span></div><div><span>one colour</span></div></div></div>'
        '<div style="display:grid;gap:10px"><span class="k-seg"><span class="is-on">faint</span><span>hidden</span></span>'
        '<div style="display:flex;gap:8px"><span class="k-btn is-main">Show the test card</span><span class="k-btn">Put back</span></div>'
        '<div style="display:flex;gap:8px"><span class="k-btn is-quiet">Cancel</span><span class="k-btn is-line k-small">Changed</span><span class="k-btn is-warn k-small">Put every setting back</span></div>'
        '<div style="display:flex;gap:6px;align-items:center"><span class="k-badge">40</span><span class="k-badge is-cool">3</span><span class="k-badge is-hot">2 changed</span><span class="k-mod"></span>'
        '<span class="k-reset">280 nits as shipped <span class="k-btn k-small">Put back</span></span></div></div></div>'
        '<div class="k-chips">' + "".join(f'<span class="k-chip{" is-on" if i not in (13, 14) else ""}" style="--st:{pal[i]}"><i></i>{i}</span>'
                                          for i in range(9, 19)) + '</div>'
        f'<div class="k-crumbs"><span>Visuals</span>{ic("chevron-right")}<span>The rule as a circuit</span>{ic("chevron-right")}<span>Network</span>{ic("chevron-right")}<span>Colours</span></div>'
        f'<div class="k-fold">{ic("chevron-down")}What changed <small>3</small></div>'
        f'<div class="k-set is-mod" style="--ctl-w:200px;--back-w:120px"><div>{ic("sunrise")}<b>Paper white</b><span>Everything that is not lit, together</span></div>'
        '<div><span class="k-slider is-mod" style="--v:50%;--s:62.5%"><i></i><b></b><u></u></span></div><div><span class="k-reset">280 as shipped</span></div></div>'
        f'<div class="k-set is-hit" style="--ctl-w:200px;--back-w:120px"><div>{ic("circuit-board")}<b>Wires that <span class="k-hl">glow</span></b><span>A wire carrying a one for more than this share of the word</span></div>'
        '<div><span class="k-slider" style="--v:75%"><i></i><b></b></span></div><div></div></div>'
        f'<div class="k-note">{ic("sun")}<span><b>This display:</b> HDR, a peak of 1037.5 nits, SDR white 280</span></div>'
        '<div class="k-tabs"><span class="is-on">Settings</span><span>Keys <span class="k-badge">95</span></span><span>Files</span></div>'
        f'<div class="k-empty">{ic("list-filter", "k-large")}<b>No setting’s name holds “glw”</b><span>Esc clears the field</span></div>'
        "</div>")
