-- The bar along the top of every tab in Rex: the experiments, their computers, Inkling, the subscriptions, the machines.
-- A Rex block, so it uses the theme's own colors, and Rex brings it back when it restarts. facts.py says what is true; this only draws it.
-- Turned on by rex.plugin in ~/.config/rex/init.lua. Never says what an experiment found.
local NAME, ROWS, GAP = "dev.research.bar", 4, 5
local read = rex.settings.facts
local facts, seen, broken = nil, 0, nil
local bars, waiting = {}, {}

-- Color says one thing only: the state. Everything that isn't happening now is dim.
local style = rex.tui.style
local plain, dim, bold = style{}, style{ dim = true }, style{ bold = true }
local STATE = { error = { "┆", "red" }, blocked = { "┃", "yellow" }, working = { "╵", "blue" }, done = { "•", "green" }, idle = { "◦", nil } }
local color = {}
for name, s in pairs(STATE) do color[name] = s[2] and style{ fg = s[2] } or dim end

local DAYS = { "sun", "mon", "tue", "wed", "thu", "fri", "sat" }
local function lasted(s) -- a length of time has letters, a time of day has a colon
  s = math.max(0, math.floor(s))
  if s < 60 then return s .. "s" elseif s < 3600 then return string.format("%dm %02ds", s / 60, s % 60) else return string.format("%dh %02dm", s / 3600, s % 3600 / 60) end
end
local function clock(t)
  if not t then return "" end
  local at, today = os.date("*t", math.floor(t)), os.date("*t", math.floor(rex.time.now()))
  local noon = os.time{ year = at.year, month = at.month, day = at.day, hour = 12 } -- Rex's Lua gives no weekday
  return (at.day ~= today.day and DAYS[(math.floor(noon / 86400) + 4) % 7 + 1] .. " " or "") .. string.format("%02d:%02d", at.hour, at.min)
end
local function line(f, y, x, width, part, ink) -- filled up to part, dim for the rest
  local full = math.min(width, math.floor(part * width + 0.5)); if part > 0 and full == 0 then full = 1 end
  f:print(x, y, ink(string.rep("━", full))); f:print(x + full, y, dim(string.rep("─", width - full)))
end
local function parts(f, y, x, width, finished, of, state) -- one piece for each request, with a space between
  local each = math.max(1, math.floor((width - of + 1) / of))
  for i = 1, of do
    local at = x + (i - 1) * (each + 1)
    if i <= finished then f:print(at, y, color.done(string.rep("━", each)))
    elseif i == finished + 1 and state ~= "idle" then f:print(at, y, color[state](string.rep(state == "working" and "╍" or "━", each)))
    else f:print(at, y, dim(string.rep("─", each))) end
  end
end
local function headed(f, y, state, right) f:print(1, y, color[state](STATE[state][1] .. " " .. state)); f:print_right(y, right) end

-- Each block: how wide it is, how much it matters when there is no room for all, how it is drawn on its own piece of the bar, and its small form.
local function needs(list) -- each is { state, who and what }
  local width = 9; for i = 1, math.min(3, #list) do width = math.max(width, rex.text.width(list[i][2]) + 2) end
  return { width = math.min(width, 44), rank = 9, draw = function(f)
    f:print(1, 1, style{ fg = "red", bold = true }("needs you"))
    for i = 1, math.min(3, #list) do
      local state, what = list[i][1], list[i][2]; if i == 3 and #list > 3 then what = #list - 2 .. " more" end
      f:print(1, i + 1, color[state](STATE[state][1] .. " " .. what))
    end
  end }
end
local function experiment(e, several, now)
  return { width = 30, rank = 8, draw = function(f)
    f:print(1, 1, bold("experiment")); if several then f:print_right(1, plain(e.name)) end
    headed(f, 2, e.state, plain("requests " .. e.finished .. "/" .. e.of))
    line(f, 3, 1, f.width, e.finished / math.max(1, e.of), e.on and color[e.state] or dim)
    if e.on then f:print(1, 4, plain(lasted(now - (e.began or now)))); f:print_right(4, dim("limit " .. clock(e.limit)))
    elseif e.ended then f:print(1, 4, dim("took " .. lasted(e.ended - e.began))); f:print_right(4, dim("ended " .. clock(e.ended))) end
  end, small = { width = 18, draw = function(f)
    f:print(1, 1, bold(several and e.name or "experiment")); headed(f, 2, e.state, e.on and plain(lasted(now - (e.began or now))) or dim(clock(e.ended)))
    line(f, 3, 1, f.width, e.finished / math.max(1, e.of), e.on and color[e.state] or dim)
    local ink = e.on and plain or dim; f:print(1, 4, ink("requests")); f:print_right(4, ink(e.finished .. "/" .. e.of))
  end } }
end
local function computers(e) -- they go away when the experiment is over, except one that failed
  local list = {}
  for _, a in ipairs(e.agents) do if e.on or a.state == "error" then list[#list + 1] = a end end
  if #list == 0 then return nil end
  local rank = { error = 1, working = 2, idle = 3, done = 4 }; for i, a in ipairs(list) do a.i = i end
  if #list > 3 then table.sort(list, function(a, b) if rank[a.state] ~= rank[b.state] then return rank[a.state] < rank[b.state] end; return a.i < b.i end) end
  local wide = 0; for _, a in ipairs(list) do wide = math.max(wide, #a.run + 1 + #a.agent) end
  return { width = 2 + wide + 2 + 17 + 2 + 11, rank = 5, draw = function(f)
    local x = 2 + wide + 3
    f:print(1, 1, bold("computers")); f:print(x, 1, dim("requests")); f:print(x + 19, 1, dim("now")); if #list + e.coming > 3 then f:print(11, 1, dim("3 of " .. #list + e.coming)) end
    for y = 2, math.min(4, #list + 1) do
      local a = list[y - 1]; local ink = a.state == "done" and dim or plain
      f:print(1, y, color[a.state](STATE[a.state][1])); f:print(3, y, ink(a.run .. " " .. a.agent)); parts(f, y, x, 12, a.finished, a.of, a.state)
      f:print(x + 13, y, ink(a.finished .. "/" .. a.of)); f:print(x + 19, y, (a.state == "error" and color.error or ink)(a.place))
    end
  end, small = { width = 26, draw = function(f)
    local seen, twice = {}, false; for _, a in ipairs(list) do twice = twice or seen[a.agent]; seen[a.agent] = true end -- then only the run tells them apart
    f:print(1, 1, bold("computers")); f:print(16, 1, dim(#list + e.coming > 3 and "3 of " .. #list + e.coming or "now"))
    for y = 2, math.min(4, #list + 1) do
      local a = list[y - 1]; local ink = a.state == "done" and dim or plain
      f:print(1, y, color[a.state](STATE[a.state][1])); f:print(3, y, ink(twice and a.run or a.agent)); f:print(16, y, (a.state == "error" and color.error or ink)(a.place))
    end
  end } }
end
local function inkling(k, now)
  return { width = 28, rank = 7, draw = function(f)
    f:print(1, 1, bold("inkling")); if k.queue > 0 then f:print_right(1, plain("queue " .. k.queue)) end
    if k.state == "working" then
      local spent = now - k.began; headed(f, 2, "working", plain(k.run .. " " .. k.what))
      if k.takes then line(f, 3, 1, f.width, math.min(1, spent / k.takes), color.working); f:print_right(4, dim(spent < k.takes and "ends in " .. lasted(k.takes - spent) or lasted(spent - k.takes) .. " late"))
      else f:print(1, 3, color.working(string.rep("╍", f.width))) end
      f:print(1, 4, plain(lasted(spent)))
    else headed(f, 2, "idle", ""); line(f, 3, 1, f.width, 0, dim); f:print(1, 4, dim(k.since and "since " .. clock(k.since) or "")) end
  end, small = { width = 18, draw = function(f)
    f:print(1, 1, bold("inkling")); if k.queue > 0 then f:print_right(1, plain("queue " .. k.queue)) end
    if k.state ~= "working" then headed(f, 2, "idle", ""); line(f, 3, 1, f.width, 0, dim); return f:print(1, 4, dim(k.since and "since " .. clock(k.since) or "")) end
    local spent = now - k.began; headed(f, 2, "working", plain(k.what))
    if not k.takes then f:print(1, 3, color.working(string.rep("╍", f.width))); return f:print(1, 4, plain(lasted(spent))) end
    line(f, 3, 1, f.width, math.min(1, spent / k.takes), color.working)
    f:print(1, 4, plain(spent < k.takes and "ends in " .. lasted(k.takes - spent) or lasted(spent - k.takes) .. " late"))
  end } }
end
local function warning(percent, limited) return not limited and plain or percent >= 95 and color.error or percent >= 80 and color.blocked or plain end -- a busy GPU or CPU is no problem, so it has no warning color
local function level(f, x, y, width, percent, limited) -- fuller is closer to the limit
  if not percent then return f:print(x + width - 1, y, dim("?")) end
  local ink = warning(percent, limited)
  line(f, y, x, width - 5, percent / 100, ink); f:print(x + width - 4, y, ink(string.format("%3d%%", percent)))
end
local function number(f, x, y, percent, limited) f:print(x, y, percent and warning(percent, limited)(string.format("%3d%%", percent)) or dim("   ?")) end
local function subscriptions(all)
  return { width = 38, rank = 6, draw = function(f)
    f:print(1, 1, bold("subscriptions")); f:print(24, 1, dim("used")); f:print(30, 1, dim("resets"))
    for i, n in ipairs{ "claude", "codex", "antigravity" } do f:print(1, i + 1, plain(n)); level(f, 14, i + 1, 14, all[n].percent, true); f:print(30, i + 1, dim(clock(all[n].resets))) end
  end, small = { width = 18, draw = function(f)
    f:print(1, 1, bold("subscriptions")); f:print(15, 1, dim("used"))
    for i, n in ipairs{ "claude", "codex", "antigravity" } do f:print(1, i + 1, plain(n)); number(f, 15, i + 1, all[n].percent, true) end
  end } }
end
local function machines(s)
  return { width = 38, rank = 4, draw = function(f)
    f:print(1, 1, bold("machines")); f:print(11, 1, dim("mac")); f:print(26, 1, dim("minisforum"))
    for i, what in ipairs{ "gpu", "cpu", "memory" } do
      f:print(1, i + 1, plain(what)); level(f, 11, i + 1, 13, s.mac[what], what == "memory"); if what ~= "gpu" then level(f, 26, i + 1, 13, s.minisforum[what], what == "memory") end
    end
  end, small = { width = 25, draw = function(f)
    f:print(1, 1, bold("machines")); f:print(11, 1, dim("mac")); f:print(16, 1, dim("minisforum"))
    for i, what in ipairs{ "gpu", "cpu", "memory" } do
      f:print(1, i + 1, plain(what)); number(f, 10, i + 1, s.mac[what], what == "memory"); if what ~= "gpu" then number(f, 22, i + 1, s.minisforum[what], what == "memory") end
    end
  end } }
end

local function draw(self, f)
  if broken then return f:print(2, 1, color.error("┆ the bar can't read the facts: " .. broken)) elseif not facts then return end
  local now, left, right = rex.time.now(), {}, {}
  local wrong = {}; for _, n in ipairs(facts.needs) do wrong[#wrong + 1] = { "error", n } end
  if now - seen > 40 then table.insert(wrong, 1, { "error", "no facts for " .. lasted(now - seen) }) end
  for _, w in pairs(waiting) do wrong[#wrong + 1] = { "blocked", w } end
  local function add(side, block) if block then side[#side + 1] = block end end
  if #wrong > 0 then add(left, needs(wrong)) end
  if type(facts.experiments) == "table" and #facts.experiments == 0 then
    add(left, { width = 30, rank = 8, draw = function(f) f:print(1, 1, bold("experiment")); headed(f, 2, "idle", ""); line(f, 3, 1, f.width, 0, dim) end })
  end
  for i, e in ipairs(type(facts.experiments) == "table" and facts.experiments or {}) do
    local a, b = experiment(e, #facts.experiments > 1, now), computers(e); add(left, a); add(left, b)
    if i > 1 then a.rank = 3.5 - i / 100; if b then b.rank = 3 - i / 100 end end
  end
  add(left, inkling(facts.inkling, now)); add(right, subscriptions(facts.subscriptions)); add(right, machines(facts))
  local gap = GAP
  local function total() local n = 2 - gap; for _, side in ipairs{ left, right } do for _, b in ipairs(side) do n = n + b.width + gap end end; return n end
  local function least(small) -- the block that matters least, among those that still have a small form or among all
    local side, at; for _, s in ipairs{ left, right } do for i, b in ipairs(s) do if (b.small or not small) and (not side or b.rank < side[at].rank) then side, at = s, i end end end
    return side, at
  end
  if total() > f.width then gap = 3 end
  while total() > f.width do -- first they get small, the least important first; only when all are small does one go
    local side, at = least(true)
    if side then side[at].small.rank = side[at].rank; side[at] = side[at].small
    elseif #left + #right > 1 then side, at = least(false); table.remove(side, at) else break end
  end
  local room, x = f.width - total(), 1
  local function put(block, first)
    if not first then for y = 1, f.height do f:print(x + (gap + 1) / 2, y, dim("│")) end; x = x + gap end
    local _, rest = f:cut_left(x); block.draw((rest:cut_left(block.width))); x = x + block.width
  end
  for i, b in ipairs(left) do put(b, i == 1) end
  if #left > 0 then x = x + room end -- the right side never moves, whatever happens on the left
  for i, b in ipairs(right) do put(b, #left == 0 and i == 1) end
end

local function run()
  local r, why = rex.exec({ read }, { env = { PATH = rex.exec.login_path() }, timeout = 60 })
  if not r then return nil, why elseif r.code ~= 0 then return nil, r.stderr:match("([^\n]*)\n*$") end
  return rex.json.decode(r.stdout)
end
local function look()
  local s, why = run(); if s then facts, seen, broken = s, rex.time.now(), nil elseif not facts then broken = why end
  for _, b in pairs(bars) do b:redraw() end
end

-- Programs tell Rex when they can't go on without you (OSC 7501), whatever they are and in whichever tab. Rex keeps the record; this reads it.
local function heed(session, block)
  local told = rex.block(block); told = told and told:program_status{}; local what
  for _, r in ipairs(told and told.records or {}) do if r.state == "blocked" then what = (r.effective_app or r.app or "a program") .. ": " .. (r.kind or "waiting") end end
  if not what then waiting[block] = nil; return end
  local view = rex.session.view{ session_id = session }; if not view then return end
  for i, w in ipairs(view.windows) do for _, l in ipairs(w.layers) do for _, b in ipairs(l.blocks) do
    if b.block_id == block then waiting[block] = (w.label:match("^Window %x+$") and "tab " .. i or w.label:lower()) .. " " .. what end
  end end end
end
local function heard(ctx) heed(ctx.session_id, ctx.block_id); for _, b in pairs(bars) do b:redraw() end end
rex.on("terminal.program_status_changed", heard); rex.on("terminal.program_status_removed", heard)
rex.on("block_closed", function(_, e) waiting[e.block_id] = nil end)

-- Its place: one along the top edge of every tab. A bar that you close stays closed in that tab.
local placed, last = {}, {}
local function inside(w) -- the bar in a tab, and the first of the other panes
  local bar, other; for _, l in ipairs(w.layers) do for _, b in ipairs(l.blocks) do if b.flavor == NAME then bar = b.block_id else other = other or b.block_id end end end
  return bar, other
end
local function tend(session)
  local view = rex.session.view{ session_id = session }; if not view then return end
  for _, w in ipairs(view.windows) do
    local bar, other = inside(w); local top = w.layers[1].layout
    local new = not placed[w.window_id]; placed[w.window_id] = true -- before any call, or two events at once would place two
    if bar and not other then rex.session.close_window{ session_id = session, window_id = w.window_id } -- nothing else is left in it
    elseif not bar and other and new then
      local made, why = rex.session.new_split{ session_id = session, anchor_id = top.split and top.split.split_id or top.block_id, direction = "vertical", side = "before", ratio = 0.08, layout = { block = { flavor = NAME, label = "research" } } }
      if made then rex.session.disown_block{ session_id = session, block_ids = made.block_ids } else rex.log("no bar in this tab: " .. why) end -- its size is the screen's to choose
    end
  end
end
if rex.settings.place ~= false then
  rex.on("session_created", function(_, e) tend(e.session.session_id) end); rex.on("window_created", function(ctx) tend(ctx.session_id) end); rex.on("block_closed", function(ctx) tend(ctx.session_id) end)
  rex.after(0, function() for _, s in ipairs(rex.session.list{} or {}) do tend(s.session_id) end end)
end
rex.on("session_view_changed", function(ctx) -- remember which pane had the keyboard in each tab
  local view = rex.session.view{ session_id = ctx.session_id }; if not view then return end
  for _, w in ipairs(view.windows) do if w.focused_block_id and not bars[w.focused_block_id] then last[w.window_id] = w.focused_block_id end end
end)
local function mine(self) -- its session, its tab, and what is below it
  local view = rex.session.view{}; for _, w in ipairs(view.windows) do local bar, other = inside(w); if bar == self.id then return view.session_id, w, other end end
end
local function fit(self) -- Rex sizes a pane by a share of the tab, so it moves its lower edge until it has its rows: steps double until one goes too far, and from then on they halve
  local c = self.cache; if not c.height or c.height == ROWS then c.tries, c.step, c.was, c.past = 0, nil, nil, nil; return end
  if c.was == c.height and rex.time.monotonic() < c.till then return end -- the screen hasn't answered the last move yet
  c.tries = (c.tries or 0) + 1; if c.tries > 20 then return end
  local session, w, other = mine(self); local split = w and w.layers[1].layout.split; if not split or not other then return end
  c.was, c.till = c.height, rex.time.monotonic() + 1.5
  if c.step and math.abs(c.step) < 0.003 then c.step, c.past = nil, nil end -- less than a row: start over
  local way = c.height < ROWS and 1 or -1; c.past = c.past or c.step and way * c.step < 0
  c.step = way * (not c.step and 0.01 or math.abs(c.step) * (c.past and 0.5 or 2))
  rex.session.resize_pane{ session_id = session, direction = "vertical", before_block_id = self.id, after_block_id = other, ratio = math.max(0.01, math.min(0.5, split.ratio + c.step)) }
end

rex.after(0, function() for _, s in ipairs(rex.session.list{} or {}) do
  local view = rex.session.view{ session_id = s.session_id }
  for _, w in ipairs(view and view.windows or {}) do for _, l in ipairs(w.layers) do for _, b in ipairs(l.blocks) do if b.creator_name == "com.superlogical.terminal" then heed(s.session_id, b.block_id) end end end end
end end)
-- Last, so that the bars are there before the first reading is.
rex.after(0, look); rex.every(4, look)

rex.block_type{ name = NAME, title = "research", description = "The research, at a glance",
  draw = function(self, f) self.cache.height = f.height; draw(self, f) end,
  create = function(self) bars[self.id] = self; self:every(1, function() self:redraw() end); self:every(0.2, function() fit(self) end) end,
  close = function(self) bars[self.id] = nil end,
  on = { focus = function(self, e) if e.focused then local session, w, other = mine(self); if w then rex.session.focus_block{ session_id = session, block_id = last[w.window_id] or other } end end end } } -- it takes no keys
