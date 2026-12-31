// ==========================================================================
// 文件：notice-collapse.js
// 功能：右侧检查器中的长说明默认只显示两行，点“更多说明”展开。
// 说明：只包一层容器并用 CSS 截断，不拆分文字，因此整句翻译（i18n.js）仍然有效；
//   展开状态按说明文字记住，检查器因修改参数而重绘后保持不变。
// ==========================================================================

const expanded = new Set()

// 估算文字占用的宽度（汉字与全角符号按 2 计），检查器不可见、无法测量时使用。
const textWidth = (text) => [...text].reduce((sum, char) => sum + (char > '\u2e7f' ? 2 : 1), 0)

// 作用：处理 root 内的 .notice；警告、含小标题或控件的说明保持全文显示。
export function collapseNotices(root) {
  for (const notice of root.querySelectorAll('.notice:not(.warning)')) {
    if (notice.querySelector('strong, button, .notice-text')) continue
    const key = notice.textContent.trim()
    const body = document.createElement('div')
    body.className = 'notice-text'
    body.append(...notice.childNodes)
    notice.append(body)
    const long = body.clientHeight ? body.scrollHeight > body.clientHeight + 2 : textWidth(key) > 90
    if (!long) { body.classList.add('open'); continue }
    const toggle = document.createElement('button')
    toggle.type = 'button'
    toggle.className = 'text-button notice-toggle'
    const update = () => {
      const open = expanded.has(key)
      body.classList.toggle('open', open)
      toggle.setAttribute('aria-expanded', String(open))
      toggle.textContent = open ? '收起说明' : '更多说明'
    }
    toggle.addEventListener('click', () => {
      if (!expanded.delete(key)) expanded.add(key)
      update()
    })
    update()
    notice.append(toggle)
  }
}
