"use client";

import Link from "next/link";
import { useRef, useState } from "react";
import { Icon, type IconName } from "@/components/Icon";
import styles from "./home.module.css";

const capabilities: {
  title: string;
  name: string;
  icon: IconName;
  copy: string;
  detail: string;
  state: string;
}[] = [
  {
    title: "图像篡改定位",
    name: "Image forensics",
    icon: "image",
    copy: "看见像素之下的修改痕迹。",
    detail:
      "结合噪声、频域与多尺度特征，定位拼接、复制移动及局部篡改，提供热力图与原图对照。",
    state: "支持图像取证",
  },
  {
    title: "AIGC 生成检测",
    name: "Synthetic media",
    icon: "sparkles",
    copy: "辨识生成内容留下的线索。",
    detail:
      "从生成模型的频空与语音特征出发，分析图像、视频及语音的生成痕迹，并展示检测结果与适用边界。",
    state: "支持图像 / 视频 / 音频",
  },
  {
    title: "视频与生理信号",
    name: "Video intelligence",
    icon: "video",
    copy: "沿着时间，寻找不一致。",
    detail:
      "融合 Deepfake 人脸空间检测、时序频空 BiGRU 与面部 rPPG 生理信号，输出关键帧定位框、帧级曲线与 95% 置信区间。",
    state: "支持视频与音视频",
  },
  {
    title: "音频伪造分析",
    name: "Audio analysis",
    icon: "audio",
    copy: "让听不见的异常显现。",
    detail:
      "结合 AASIST 原始波形图注意力网络与 LFCC 相位群时延网络，检出语音合成、声纹克隆与声码器频谱伪影。",
    state: "支持音频与伴随音轨",
  },
];

function EvidenceSculpture() {
  const ref = useRef<HTMLDivElement>(null);
  const [paused, setPaused] = useState(false);
  return (
    <div
      className={`${styles.visual} ${paused ? styles.paused : ""}`}
      onPointerMove={(event) => {
        if (
          event.pointerType !== "mouse" ||
          matchMedia("(prefers-reduced-motion: reduce)").matches
        )
          return;
        const box = event.currentTarget.getBoundingClientRect();
        ref.current?.style.setProperty(
          "--rx",
          `${(event.clientY - box.top - box.height / 2) / 55}deg`,
        );
        ref.current?.style.setProperty(
          "--ry",
          `${(event.clientX - box.left - box.width / 2) / 45}deg`,
        );
      }}
      onPointerLeave={() => {
        ref.current?.style.setProperty("--rx", "0deg");
        ref.current?.style.setProperty("--ry", "0deg");
      }}
    >
      <div className={styles.visualGrid} aria-hidden="true" />
      <div className={styles.visualTop}>
        <span>
          <i /> 多层证据解析
        </span>
        <span>交互示意 / 非检测结果</span>
      </div>
      <div className={styles.parallax} ref={ref} aria-hidden="true">
        <div className={styles.sculpture}>
          <div className={`${styles.plate} ${styles.plateBase}`}>
            <span>Evidence fusion</span>
            <div className={styles.crosshair} />
          </div>
          <div className={`${styles.plate} ${styles.plateMiddle}`}>
            <span>Feature mapping</span>
            <div className={styles.pixelGrid}>
              {Array.from({ length: 64 }, (_, i) => (
                <i
                  key={i}
                  style={{ opacity: ((i * 17 + 13) % 11) / 13 + 0.12 }}
                />
              ))}
            </div>
          </div>
          <div className={`${styles.plate} ${styles.plateTop}`}>
            <span>Signal extraction</span>
            <svg viewBox="0 0 280 280" fill="none">
              <g stroke="currentColor" strokeWidth="1.5">
                {Array.from({ length: 22 }, (_, i) => (
                  <path
                    key={i}
                    d={`M ${140 - i * 4.7} ${217 - i * 1.5} C ${85 - i * 3.6} ${178 + i * 2}, ${185 + i * 3.6} ${105 - i * 3.5}, 140 ${92 - i * 2.8} C ${85 - i * 3} ${77 - i * 2}, ${66 - i * 1.8} ${168 + i * 2.5}, ${108 - i * 3.7} ${191 + i * 2.5}`}
                  />
                ))}
              </g>
              <circle
                cx="140"
                cy="140"
                r="105"
                stroke="currentColor"
                strokeDasharray="2 8"
                opacity=".4"
              />
            </svg>
            <div className={styles.scanLine} />
          </div>
          <div className={styles.orbit} />
          <div className={styles.orbitTwo} />
        </div>
      </div>
      <div className={`${styles.callout} ${styles.calloutOne}`}>
        <span className={styles.calloutDot} />
        <div>
          提取细微特征<small>Pixel-level signals</small>
        </div>
      </div>
      <div className={`${styles.callout} ${styles.calloutTwo}`}>
        <Icon name="layers" size={19} />
        <div>
          融合多维证据<small>Traceable by design</small>
        </div>
      </div>
      <div className={styles.visualBottom}>
        <span>移动鼠标，探索证据的不同维度</span>
        <button
          type="button"
          onClick={() => setPaused(!paused)}
          aria-pressed={paused}
        >
          {paused ? "播放动效" : "暂停动效"}
          <Icon name={paused ? "play" : "activity"} size={14} />
        </button>
      </div>
    </div>
  );
}

export default function HomePage() {
  const [active, setActive] = useState(0);
  const current = capabilities[active];
  return (
    <div className={styles.site}>
      <a className={styles.skip} href="#main">
        跳至主要内容
      </a>
      <header className={styles.header}>
        <div className={styles.navInner}>
          <Link href="/" className={styles.logo} aria-label="鉴微首页">
            <span className={styles.logoMark}>
              <Icon name="scan" size={25} />
            </span>
            <strong>
              鉴微<span>Jianwei</span>
            </strong>
          </Link>
          <nav className={styles.nav} aria-label="主导航">
            <a href="#capabilities">产品能力</a>
            <a href="#workflow">取证流程</a>
            <a href="#principles">可信设计</a>
          </nav>
          <Link href="/workspace" className={styles.navCta}>
            进入工作台 <span>↗</span>
          </Link>
        </div>
      </header>
      <main id="main">
        <section className={styles.hero}>
          <div className={styles.heroCopy}>
            <div className={styles.intro}>
              <span /> 多模态数字取证智能体
            </div>
            <h1>
              洞见细微。
              <br />
              让真实有迹可循。
            </h1>
            <p>
              在真假交织的数字世界，深入每一个像素、每一帧画面、每一段声音。将分散的线索，汇成可追溯的证据。
            </p>
            <div className={styles.actions}>
              <Link href="/workspace" className={styles.primary}>
                开始取证分析 <Icon name="scan" size={18} />
              </Link>
              <a href="#capabilities" className={styles.secondary}>
                探索产品能力 <span>↘</span>
              </a>
            </div>
            <div className={styles.heroNote}>
              <Icon name="shield" size={15} />
              <span>可解释分析</span>
              <i />
              <span>完整证据链</span>
              <i />
              <span>人工复核友好</span>
            </div>
          </div>
          <EvidenceSculpture />
        </section>
        <section className={styles.foundation} aria-label="技术基础">
          <span>以成熟开源模型为基础</span>
          <div>
            <b>TruFor</b>
            <b>MVSS-Net</b>
            <b>PSCC-Net</b>
            <b>DeepfakeBench</b>
            <b>AASIST</b>
          </div>
          <small>多模型协同，交叉检验</small>
        </section>
        <section id="capabilities" className={styles.capabilities}>
          <div className={styles.sectionHead}>
            <div>
              <span className={styles.sectionLabel}>从内容到证据</span>
              <h2>不同媒介，同一种求真。</h2>
            </div>
            <p>
              让复杂的取证能力融入清晰的工作流。
              <br />
              发现线索，也如实呈现不确定性。
            </p>
          </div>
          <div className={styles.capLayout}>
            <div
              className={styles.capTabs}
              role="tablist"
              aria-label="取证能力"
            >
              {capabilities.map((cap, index) => (
                <button
                  key={cap.name}
                  type="button"
                  id={`cap-tab-${index}`}
                  role="tab"
                  aria-selected={active === index}
                  aria-controls="cap-panel"
                  tabIndex={active === index ? 0 : -1}
                  className={active === index ? styles.activeTab : ""}
                  onClick={() => setActive(index)}
                  onKeyDown={(event) => {
                    let next = index;
                    if (event.key === "ArrowDown" || event.key === "ArrowRight")
                      next = (index + 1) % 4;
                    else if (
                      event.key === "ArrowUp" ||
                      event.key === "ArrowLeft"
                    )
                      next = (index + 3) % 4;
                    else if (event.key === "Home") next = 0;
                    else if (event.key === "End") next = 3;
                    else return;
                    event.preventDefault();
                    setActive(next);
                    document.getElementById(`cap-tab-${next}`)?.focus();
                  }}
                >
                  <Icon name={cap.icon} size={23} />
                  <span>
                    {cap.title}
                    <small>{cap.name}</small>
                  </span>
                  <span className={styles.tabArrow}>↗</span>
                </button>
              ))}
            </div>
            <div
              className={styles.capPanel}
              id="cap-panel"
              role="tabpanel"
              aria-labelledby={`cap-tab-${active}`}
              tabIndex={0}
            >
              <div className={styles.signalPreview} aria-hidden="true">
                <div className={styles.previewFrame}>
                  <Icon name={current.icon} size={66} />
                  {Array.from({ length: 23 }, (_, i) => (
                    <i
                      key={i}
                      style={{
                        height: `${18 + ((i * 23 + active * 11) % 61)}%`,
                      }}
                    />
                  ))}
                </div>
                <span>{current.name} / 示意图</span>
              </div>
              <div className={styles.capDetail}>
                <span className={styles.state}>{current.state}</span>
                <h3>{current.copy}</h3>
                <p>{current.detail}</p>
                <Link href="/workspace">
                  前往工作台 <span>↗</span>
                </Link>
              </div>
            </div>
          </div>
        </section>
        <section id="workflow" className={styles.workflow}>
          <div className={styles.sectionHead}>
            <div>
              <span className={styles.sectionLabel}>一条连贯的证据链</span>
              <h2>从提交检材，到理解结果。</h2>
            </div>
            <Link href="/workspace" className={styles.secondary}>
              体验完整流程 ↗
            </Link>
          </div>
          <div className={styles.steps}>
            {[
              [
                "01",
                "提交检材",
                "上传图像、视频或音频，选择篡改取证或 AIGC 检测。",
                "upload",
              ],
              [
                "02",
                "协同分析",
                "智能体规划任务，调度算子，实时呈现执行过程。",
                "cpu",
              ],
              [
                "03",
                "证据融合",
                "对照多通道结果，查看可疑区域与证据之间的关联。",
                "layers",
              ],
              [
                "04",
                "复核与报告",
                "结合适用边界理解结论，导出报告供进一步复核。",
                "file",
              ],
            ].map(([n, title, desc, icon]) => (
              <article key={n}>
                <div>
                  <span>{n}</span>
                  <Icon name={icon as IconName} size={22} />
                </div>
                <h3>{title}</h3>
                <p>{desc}</p>
              </article>
            ))}
          </div>
        </section>
        <section id="principles" className={styles.principles}>
          <div className={styles.principleIntro}>
            <Icon name="shield" size={32} />
            <h2>
              可信，源于
              <br />
              每一步都可追溯。
            </h2>
            <p>
              取证的价值，不止于一个分数。
              <br />
              更在于结论背后，经得起审视的依据。
            </p>
          </div>
          <div className={styles.principleList}>
            <article>
              <h3>保留分析过程</h3>
              <p>从算子执行到证据融合，用实时事件与统一记录还原分析路径。</p>
            </article>
            <article>
              <h3>让结果可解释</h3>
              <p>结合热力图、证据时间线与多通道结果，为人工复核提供线索。</p>
            </article>
            <article>
              <h3>明确能力边界</h3>
              <p>
                压缩与重编码可能削弱检测能力；未发现异常不代表绝对真实。证据不足或超出标定范围时如实提示人工复核。
              </p>
            </article>
          </div>
        </section>
        <section className={styles.cta}>
          <div>
            <h2>下一份证据，从这里开始。</h2>
            <p>让技术深入细节，让判断回到证据。</p>
          </div>
          <Link href="/workspace" className={styles.primary}>
            进入取证工作台 <span>↗</span>
          </Link>
        </section>
      </main>
      <footer className={styles.footer}>
        <Link href="/" className={styles.logo}>
          <span className={styles.logoMark}>
            <Icon name="scan" size={22} />
          </span>
          <strong>
            鉴微<span>Jianwei</span>
          </strong>
        </Link>
        <span>多模态数字取证智能体平台</span>
        <a href="#principles">辅助分析，为专业判断提供依据</a>
      </footer>
    </div>
  );
}
