-- Pandoc filter for rapide.md: title block, numbered section headings,
-- contents with page numbers, figures and captions.
local stringify = pandoc.utils.stringify
local function latex(s) return pandoc.RawBlock('latex', s) end
local function inlines(xs)
  return pandoc.write(pandoc.Pandoc({pandoc.Plain(xs)}), 'latex')
end

function Pandoc(doc)
  local out, titled, contents = {}, false, false
  for _, b in ipairs(doc.blocks) do
    if b.t == 'Header' and b.level == 1 and not titled then
      titled = true
      doc.meta['title-meta'] = pandoc.MetaString(stringify(b.content))
      out[#out + 1] = latex('\\reporttitle{' .. inlines(b.content) .. '}')
    elseif b.t == 'Para' and #b.content == 1 and b.content[1].t == 'Emph' and
        stringify(b):match('^Technical report draft') then
      out[#out + 1] = latex('\\renewcommand{\\reportdate}{' ..
                            stringify(b):match('· (.*)$') .. '}')
    elseif b.t == 'Header' and b.level == 1 then
      local text = stringify(b.content)
      local n, rest = text:match('^(%w+) | (.*)$')
      out[#out + 1] = latex('\\clearpage')
      b.content = {pandoc.Str(n .. '.'), pandoc.Space(), pandoc.Str(rest)}
      out[#out + 1] = b
    elseif b.t == 'Header' then
      contents = stringify(b.content) == 'Table of contents'
      out[#out + 1] = b
    elseif b.t == 'BulletList' and contents then
      contents = false
      local rows = {'\\begin{multicols}{2}\\raggedright'}
      for _, item in ipairs(b.content) do
        local link = item[1].content[1]
        local n, rest = stringify(link.content):match('^(%w+)%. (.*)$')
        rows[#rows + 1] = string.format('\\contentsrow{%s}{%s}{%s}', n, rest,
                                        link.target:sub(2))
      end
      rows[#rows + 1] = '\\end{multicols}'
      out[#out + 1] = latex(table.concat(rows, '\n'))
    elseif b.t == 'HorizontalRule' then
      -- Sections already start on a new page.
    elseif b.t == 'Para' and #b.content == 1 and b.content[1].t == 'Image' then
      local image = b.content[1]
      image.attributes.width = '100%'
      out[#out + 1] = latex('\\begin{center}')
      out[#out + 1] = pandoc.Plain({image})
      out[#out + 1] = latex('\\end{center}')
    elseif b.t == 'Para' and #b.content == 1 and b.content[1].t == 'Emph' and
        stringify(b):match('^[FT][a-z]+ %w+%. ') then
      local body = inlines(b.content[1].content)
      local label, rest = body:match('^(%a+ %w+%.) (.*)$')
      out[#out + 1] = latex('\\reportcaption{' .. label .. '}{' .. rest .. '}')
    else
      out[#out + 1] = b
    end
  end
  doc.blocks = out
  return doc
end
