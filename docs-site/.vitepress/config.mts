import { defineConfig } from 'vitepress';

/**
 * GitHub-compatible heading slugifier (matches test/test_doc_links.py::_slug)
 * so cross-page `#anchor` links work identically on GitHub and VitePress.
 */
function githubSlugify(heading: string): string {
  return heading
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/<[^>]+>/g, '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}_\- ]/gu, '')
    .replace(/ /g, '-');
}

export default defineConfig({
  base: '/finesub/',
  lang: 'zh-CN',
  title: 'FineSub',
  description: '把长音频、直播录像与播客变成精修级中文字幕的本地管线',
  srcDir: '.generated',
  cleanUrls: true,
  lastUpdated: false,
  markdown: {
    anchor: {
      slugify: githubSlugify
    }
  },
  ignoreDeadLinks: [
    // Interactive showcase HTML is copied to public/showcase/index.html
    /^\/showcase\//
  ],

  themeConfig: {
    siteTitle: 'FineSub',
    nav: [
      { text: '快速上手', link: '/quickstart/' },
      { text: '完整手册', link: '/manual' },
      { text: '实战示例', link: '/examples/' },
      { text: '效果对比', link: '/showcase/index.html', target: '_blank' },
      { text: '更新日志', link: '/changelog' }
    ],

    sidebar: [
      {
        text: '第一级：快速上手',
        collapsed: false,
        items: [
          { text: '上手总览', link: '/quickstart/' },
          { text: '1. 安装 FineSub', link: '/quickstart/install' },
          { text: '2. 接入 AI 纠错翻译', link: '/quickstart/setup-ai' },
          { text: '3. 跑出第一份中文字幕', link: '/quickstart/first-subtitle' }
        ]
      },
      {
        text: '第二级：核心工作流',
        collapsed: false,
        items: [
          { text: '运行产物与阶段控制', link: '/guide/outputs' },
          { text: '转写后端选择', link: '/guide/asr-backends' },
          { text: '说话人分离', link: '/guide/diarization' },
          { text: '中文素材处理', link: '/guide/chinese' },
          { text: '批量处理', link: '/guide/batch' }
        ]
      },
      {
        text: '第二级：进阶增强',
        collapsed: false,
        items: [
          { text: '知识库与翻译风格', link: '/guide/knowledge' },
          { text: '背景媒体与直播弹幕（旁轨）', link: '/guide/side-tracks' },
          { text: '自建共享知识库', link: '/guide/share-server' },
          { text: '让 AI Agent 替你调用与维护', link: '/guide/use-with-agent' }
        ]
      },
      {
        text: '第二级：模型与本机订阅',
        collapsed: false,
        items: [
          { text: '模型一览与选型', link: '/guide/models' },
          { text: '模型路由与代理', link: '/guide/model-routing' },
          { text: '接入自定义模型与端点', link: '/guide/custom-models' },
          { text: '用本机 AI 订阅跑', link: '/guide/agent' }
        ]
      },
      {
        text: '第二级：配置、硬件与排查',
        collapsed: false,
        items: [
          { text: '参数调优参考', link: '/guide/tuning' },
          { text: '环境变量与 API Key 详解', link: '/guide/env' },
          { text: '硬件、磁盘与维护', link: '/guide/resources' },
          { text: '从源码安装', link: '/guide/source-install' },
          { text: '故障排查速查表', link: '/guide/troubleshooting' }
        ]
      },
      {
        text: '第三级：精确参考（Agent / 进阶）',
        collapsed: true,
        items: [
          { text: '精确参考总入口（Agent 路由）', link: '/reference/' },
          { text: '命令行选项与配置全表', link: '/reference/cli-options' },
          { text: '重跑清理与批量控制面', link: '/reference/rerun-and-batch' },
          { text: '转写后端与说话人分离细节', link: '/reference/asr-and-diarization' },
          { text: '模型路由与自定义端点参考', link: '/reference/routing-and-custom-models' },
          { text: '本机 Agent、运行环境与 Key 池', link: '/reference/agent-and-runtime' },
          { text: '知识库、资料吸收与旁轨参考', link: '/reference/knowledge-and-sidetracks' }
        ]
      },
      {
        text: '实战示例',
        collapsed: false,
        items: [
          { text: '示例总览', link: '/examples/' },
          { text: '日语游戏直播切片实战', link: '/examples/walkthrough-ja-stream/' },
          { text: '多人陪看 + 旁轨与弹幕', link: '/examples/walkthrough-multi-speaker-sidetrack/' },
          { text: '批量处理与推荐配置', link: '/examples/walkthrough-batch/' },
          { text: '知识库迷你样板', link: '/examples/knowledge/' }
        ]
      }
    ],

    search: {
      provider: 'local',
      options: {
        translations: {
          button: {
            buttonText: '搜索手册',
            buttonAriaLabel: '搜索手册'
          },
          modal: {
            noResultsText: '没有找到相关内容',
            resetButtonTitle: '清除查询条件',
            footer: {
              selectText: '选择',
              navigateText: '切换',
              closeText: '关闭'
            }
          }
        }
      }
    },

    outline: {
      label: '本页目录',
      level: [2, 3]
    },

    docFooter: {
      prev: '上一页',
      next: '下一页'
    },

    editLink: {
      pattern: 'https://github.com/caca2331/finesub/tree/main/docs/manual',
      text: '在 GitHub 上查看文档源码'
    },

    socialLinks: [
      { icon: 'github', link: 'https://github.com/caca2331/finesub' }
    ],

    footer: {
      message: '基于 GPL-3.0-or-later 开源 · 提示词模板采用 CC BY-SA 4.0',
      copyright: 'FineSub Documentation'
    }
  }
});
