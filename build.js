import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import matter from "gray-matter";
import MarkdownIt from "markdown-it";
import footnote from "markdown-it-footnote";
import texmath from "markdown-it-texmath";
import prettier from "prettier";

import { mathjax } from "@mathjax/src/js/mathjax.js";
import { TeX } from "@mathjax/src/js/input/tex.js";
import { CHTML } from "@mathjax/src/js/output/chtml.js";
import { liteAdaptor } from "@mathjax/src/js/adaptors/liteAdaptor.js";
import { RegisterHTMLHandler } from "@mathjax/src/js/handlers/html.js";
import "@mathjax/src/js/util/asyncLoad/esm.js";
import "@mathjax/src/js/input/tex/base/BaseConfiguration.js";
import "@mathjax/src/js/input/tex/ams/AmsConfiguration.js";
import { MathJaxStix2Font } from "@mathjax/mathjax-stix2-font/js/chtml.js";

// ================ constants ================ //

// ---------------- files ---------------- //

const ROOT_DIRECTORY = path.dirname(fileURLToPath(import.meta.url));
const BLOG_DIRECTORY = "blog";
const PUBLICATIONS_DIRECTORY = "publications";
const SOURCE_NAME = "index.md";
const PAGE_NAME = "index.html";
const STYLE_SHEET_NAME = "style.css";

// ---------------- fonts ---------------- //

const FONT_HOST = "https://cdn.jsdelivr.net";

// NOTE: The x-height is that of the text font in ems, as a browser measures it (the height of 1ex).
const TEXT_FONT = { package: "@fontsource/geist@5.3.1", styles: ["400", "400-italic", "700"], xHeight: 0.53 };

const MATH_FONT = { data: MathJaxStix2Font, package: "@mathjax/mathjax-stix2-font@4.1.3" };

// ---------------- mathematics ---------------- //

const TEX_PACKAGES = ["base", "ams"];
const TEX_TAGS = "ams";

// ---------------- page ---------------- //

const LANGUAGE = "en";
const REFERENCES_TITLE = "References";

// ================ functions ================ //

// ---------------- files ---------------- //

function readSource(directory) {
    return matter(fs.readFileSync(path.join(directory, SOURCE_NAME), "utf8"));
}

async function writePage(directory, page) {
    const pagePath = path.join(directory, PAGE_NAME);
    const options = { ...(await prettier.resolveConfig(pagePath)), filepath: pagePath };
    fs.writeFileSync(pagePath, await prettier.format(page, options));
    console.log(`${path.relative(ROOT_DIRECTORY, path.join(directory, SOURCE_NAME))} -> ${PAGE_NAME}`);
}

function getRootPath(directory) {
    return path.relative(directory, ROOT_DIRECTORY).split(path.sep).join("/");
}

function resolveUrl(url, rootPath) {
    return /^[a-z]+:/.test(url) ? url : path.posix.join(rootPath, url);
}

// ---------------- mathematics ---------------- //

async function createTypesetter() {
    const adaptor = liteAdaptor();
    RegisterHTMLHandler(adaptor);
    const tex = new TeX({ packages: TEX_PACKAGES, tags: TEX_TAGS });
    const chtml = new CHTML({ fontData: MATH_FONT.data, fontURL: `${FONT_HOST}/npm/${MATH_FONT.package}/chtml/woff2` });
    const document = mathjax.document("", { InputJax: tex, OutputJax: chtml });
    await chtml.font.loadDynamicFiles();
    const scale = TEXT_FONT.xHeight / chtml.font.params.x_height;
    return {
        typeset: (source, display) => adaptor.outerHTML(document.convert(source, { display, scale })),
        getStyleSheet: () => adaptor.cssText(chtml.styleSheet(document)),
    };
}

// ---------------- markdown ---------------- //

function createMarkdown(typesetter) {
    const markdown = new MarkdownIt({ html: true });
    // NOTE: The plugin only finds the math. Its engine is not used, since the rules below typeset it.
    markdown.use(texmath, { engine: { renderToString: () => "" }, delimiters: "dollars" });
    markdown.use(footnote);

    const rules = markdown.renderer.rules;
    rules.math_inline = (tokens, index) => typesetter.typeset(tokens[index].content, false);
    rules.math_block = (tokens, index) =>
        `<div class="equation">${typesetter.typeset(tokens[index].content, true)}</div>\n`;

    const getNumber = (tokens, index) => tokens[index].meta.id + 1;
    rules.footnote_ref = (tokens, index) => {
        const number = getNumber(tokens, index);
        return `<sup><a href="#reference-${number}">[${number}]</a></sup>`;
    };
    rules.footnote_block_open = () => `<h2>${REFERENCES_TITLE}</h2>\n<ol>\n`;
    rules.footnote_block_close = () => "</ol>\n";
    rules.footnote_open = (tokens, index) => `<li id="reference-${getNumber(tokens, index)}">\n`;
    rules.footnote_close = () => "</li>\n";
    rules.footnote_anchor = () => "";
    return markdown;
}

function renderSections(markdown, source) {
    const environment = {};
    const tokens = markdown.parse(source, environment);
    const isStart = (token) =>
        (token.type === "heading_open" && token.tag === "h2") || token.type === "footnote_block_open";
    const starts = tokens.flatMap((token, index) => (index > 0 && isStart(token) ? [index] : []));
    const bounds = [0, ...starts, tokens.length];
    return bounds
        .slice(0, -1)
        .map((start, index) =>
            markdown.renderer.render(tokens.slice(start, bounds[index + 1]), markdown.options, environment),
        )
        .map((section) => renderSection(section))
        .join("\n");
}

// ---------------- page ---------------- //

const { escapeHtml } = new MarkdownIt().utils;

function renderLinks(links, rootPath) {
    return Object.entries(links)
        .map(([name, url]) => `<a href="${escapeHtml(resolveUrl(url, rootPath))}">${escapeHtml(name)}</a>`)
        .join(" |\n");
}

function renderTeaser({ source, description, width, height }, className) {
    const name = className ? ` class="${className}"` : "";
    return `<img${name} src="${escapeHtml(source)}" alt="${escapeHtml(
        description,
    )}" width="${width}" height="${height}" />`;
}

function renderPosts(posts, rootPath) {
    return posts
        .map(({ title, date, teaser, url }) =>
            [
                `<h3>${renderLinks({ [title]: url }, rootPath)}</h3>`,
                `<p>${escapeHtml(date)}</p>`,
                ...(teaser
                    ? [renderTeaser({ ...teaser, source: resolveUrl(path.posix.join(url, teaser.source), rootPath) })]
                    : []),
            ].join("\n"),
        )
        .join("\n");
}

function renderPublications(publications, rootPath) {
    const markdown = new MarkdownIt();
    return publications
        .map(({ title, authors, venue, year, links }) =>
            [
                `<h3>${escapeHtml(title)}</h3>`,
                `<p>`,
                `${markdown.renderInline(authors)}<br />`,
                `<em>${escapeHtml(venue)}</em>, ${year}<br />`,
                renderLinks(links, rootPath),
                `</p>`,
            ].join("\n"),
        )
        .join("\n");
}

function renderSection(content, title) {
    const heading = title ? `<h2>${escapeHtml(title)}</h2>\n` : "";
    return `<section>\n${heading}${content}\n</section>\n`;
}

function renderPage(
    { title, description, date, links, scripts = [], teaser },
    navigation,
    sections,
    rootPath,
    styleSheet,
) {
    const fonts = TEXT_FONT.styles.map((style) => `${FONT_HOST}/npm/${TEXT_FONT.package}/${style}.css`);
    const head = [
        `<meta charset="utf-8" />`,
        `<meta name="viewport" content="width=device-width, initial-scale=1" />`,
        `<title>${escapeHtml(title)}</title>`,
        `<meta name="description" content="${escapeHtml(description)}" />`,
        `<link rel="preconnect" href="${FONT_HOST}" crossorigin />`,
        ...fonts.map((font) => `<link rel="stylesheet" href="${font}" />`),
        `<link rel="stylesheet" href="${resolveUrl(STYLE_SHEET_NAME, rootPath)}" />`,
        ...(styleSheet ? [`<style>\n${styleSheet}\n</style>`] : []),
        ...scripts.map((script) => `<script type="module" src="${script}"></script>`),
    ];
    const header = [
        `<h1>${escapeHtml(title)}</h1>`,
        ...(date ? [`<p>${escapeHtml(date)}</p>`] : []),
        ...(links ? [`<p>\n${renderLinks(links, rootPath)}\n</p>`] : []),
        ...(teaser ? [renderTeaser(teaser, "teaser")] : []),
    ];
    return `<!doctype html>
<html lang="${LANGUAGE}">
<head>
${head.join("\n")}
</head>

<body>
<nav>
${renderLinks(navigation, rootPath)}
</nav>

<main>
<header>
${header.join("\n")}
</header>

${sections}</main>
</body>
</html>
`;
}

// ================ main ================ //

const blogDirectory = path.join(ROOT_DIRECTORY, BLOG_DIRECTORY);
const publicationsDirectory = path.join(ROOT_DIRECTORY, PUBLICATIONS_DIRECTORY);

const { data: homePage } = readSource(ROOT_DIRECTORY);
const { data: blogPage } = readSource(blogDirectory);
const { data: publicationsPage } = readSource(publicationsDirectory);
const { navigation } = homePage;

const posts = [];
for (const name of fs.readdirSync(blogDirectory)) {
    const directory = path.join(blogDirectory, name);
    if (!fs.existsSync(path.join(directory, SOURCE_NAME))) continue;
    const { data: postPage, content } = readSource(directory);
    const typesetter = await createTypesetter();
    const sections = renderSections(createMarkdown(typesetter), content);
    const rootPath = getRootPath(directory);
    await writePage(directory, renderPage(postPage, navigation, sections, rootPath, typesetter.getStyleSheet()));
    posts.push({ ...postPage, url: `${BLOG_DIRECTORY}/${name}/` });
}
posts.sort((post1, post2) => new Date(post2.date) - new Date(post1.date));

const lists = [
    { directory: blogDirectory, page: blogPage, render: (rootPath) => renderPosts(posts, rootPath) },
    {
        directory: publicationsDirectory,
        page: publicationsPage,
        render: (rootPath) => renderPublications(publicationsPage.publications, rootPath),
    },
];
for (const { directory, page, render } of lists) {
    const rootPath = getRootPath(directory);
    await writePage(directory, renderPage(page, navigation, renderSection(render(rootPath)), rootPath));
}

const rootPath = getRootPath(ROOT_DIRECTORY);
const sections = lists.map(({ page, render }) => renderSection(render(rootPath), page.title)).join("\n");
await writePage(ROOT_DIRECTORY, renderPage(homePage, navigation, sections, rootPath));
