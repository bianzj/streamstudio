// ==========================================================================
// 文件：dialog-focus.js
// 功能：主界面自绘对话框（.drawer-backdrop）的无障碍属性与键盘焦点。
// 说明：各对话框仍由 main.js 用 hidden 开关；这里只观察 hidden 的变化：
//   打开时记住原焦点并把焦点移进对话框，Tab 只在对话框内循环，关闭后焦点回到原处。
// ==========================================================================

const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]):not([type="hidden"]), select:not([disabled]), textarea:not([disabled]), summary, [tabindex]:not([tabindex="-1"])'

// 列出对话框内当前可见、可聚焦的控件。
const focusable = (root) => [...root.querySelectorAll(FOCUSABLE)].filter((element) => element.getClientRects().length)

// 对话框内首选的初始焦点：第一个可编辑的输入控件，没有则取第一个可聚焦控件。
function initialFocus(root) {
  const items = focusable(root)
  return items.find((element) => element.matches('input:not([readonly]), select, textarea:not([readonly])')) || items[0]
}

// 记录打开对话框的控件：检查器可能重绘，所以同时记下对象序号与类名，便于找回新的同一按钮。
let lastFocused = null
document.addEventListener('focusin', (event) => { if (!event.target.closest('.drawer-backdrop')) lastFocused = event.target })
function openerOf(element) {
  if (!element || element === document.body) return null
  const card = element.closest('[data-index]')
  const action = [...element.classList].find((name) => name.startsWith('object-'))
  return { element, menu: element.closest('.menu')?.querySelector('.menu-trigger'),
    selector: element.id ? `#${CSS.escape(element.id)}` : card && action ? `[data-index="${CSS.escape(card.dataset.index)}"] .${action}` : '' }
}

// 焦点还给原控件；菜单项已随菜单收起时还给菜单按钮，按钮已重绘时找新的同一按钮。
function restoreFocus(opener) {
  const visible = (element) => element?.isConnected && element.getClientRects().length
  const target = [opener.element, opener.selector && document.querySelector(opener.selector), opener.menu].find(visible)
  target?.focus()
}

// 作用：为页面上全部 .drawer-backdrop 补 role / aria-modal / 标题关联，并接管焦点。main.js 启动时调用一次。
export function bindDialogFocus() {
  for (const [index, backdrop] of [...document.querySelectorAll('.drawer-backdrop')].entries()) {
    const panel = backdrop.firstElementChild
    if (!panel) continue
    panel.setAttribute('role', 'dialog')
    panel.setAttribute('aria-modal', 'true')
    const title = panel.querySelector('h2')
    if (title && !panel.hasAttribute('aria-labelledby')) {
      title.id ||= `dialogTitle${index}`
      panel.setAttribute('aria-labelledby', title.id)
    }
    let previous = null
    let open = !backdrop.hidden
    new MutationObserver(() => {
      if (open === !backdrop.hidden) return
      open = !backdrop.hidden
      if (open) {
        const active = document.activeElement
        previous = openerOf(active === document.body || backdrop.contains(active) ? lastFocused : active)
        // 打开函数可能自己安排了焦点（setTimeout 0），排在它之后，只在焦点仍在外面时才移入。
        setTimeout(() => { if (!backdrop.hidden && !backdrop.contains(document.activeElement)) initialFocus(panel)?.focus() }, 30)
      } else {
        const opener = previous
        previous = null
        // 等检查器重绘完再还原；期间焦点已移到别处（如接着打开另一个对话框）则不再干预。
        if (opener) setTimeout(() => {
          const active = document.activeElement
          if (backdrop.hidden && (active === document.body || backdrop.contains(active))) restoreFocus(opener)
        }, 30)
      }
    }).observe(backdrop, { attributes: true, attributeFilter: ['hidden'] })
    backdrop.addEventListener('keydown', (event) => {
      if (event.key !== 'Tab') return
      const items = focusable(panel)
      if (!items.length) return
      const first = items[0]
      const last = items.at(-1)
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus() }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus() }
    })
  }
}
