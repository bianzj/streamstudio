// 第 005 号案例的时间轴：同步两幅热红外图，手动拖动或页面隐藏时停止轮播。
(()=>{const slider=document.getElementById('time'),button=document.getElementById('play'),clock=document.getElementById('clock');let timer=null;
// 用两位小时同时更新时钟、成对帧路径和图像替代文本。
function show(){const h=Number(slider.value),s=String(h).padStart(2,'0');clock.textContent=s+':00';for(const [id,scenario,name] of [['open-frame','grass','无光伏草场'],['pv-frame','pv_grass','光伏草场']]){const image=document.getElementById(id);image.src=`assets/frames/${scenario}-${s}.png`;image.alt=`${s}时${name}热红外亮温`}}
// 清除定时器，恢复按钮的可见文字和无障碍标签。
function pause(){clearInterval(timer);timer=null;button.textContent='播放';button.setAttribute('aria-label','播放全天变化')}
// 每 700 ms 切换一帧，第二天的 24:00 之后回到 00:00。
slider.addEventListener('input',()=>{pause();show()});button.addEventListener('click',()=>{if(timer){pause();return}timer=setInterval(()=>{slider.value=(Number(slider.value)+1)%25;show()},700);button.textContent='暂停';button.setAttribute('aria-label','暂停全天变化')});document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});show()})();
