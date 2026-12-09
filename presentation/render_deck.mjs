import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const { chromium } = await import(process.env.RECSYS_PLAYWRIGHT_MODULE || 'playwright');

const source = path.resolve(process.argv[2]);
const qaDirectory = path.resolve(process.argv[3]);
await fs.mkdir(qaDirectory, { recursive: true });
const browser = await chromium.launch({
  ...(process.env.CHROME_BIN ? { executablePath: process.env.CHROME_BIN } : {}),
  headless: true,
  args: ['--font-render-hinting=none'],
});
try {
  const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 0.75 });
  await page.route(/^https?:/, route => route.abort());
  await page.goto(pathToFileURL(source).href);
  await page.evaluate(() => document.fonts.ready);
  const slides = page.locator('section.slide');
  const count = await slides.count();
  const checks = await page.evaluate(() => [...document.querySelectorAll('section.slide')].map((slide, i) => {
    const bounds = slide.getBoundingClientRect();
    const footer = slide.querySelector('.foot').getBoundingClientRect();
    const text = [...slide.querySelectorAll('h1,p,td,th,.formula,svg text,.cover-sub,.cover-authors,.repo-link')];
    const issues = text.flatMap(el => {
      const box = el.getBoundingClientRect();
      const isHidden = box.width === 0 && box.height === 0;
      if (isHidden) return [];
      const problems = [];
      if (box.left < bounds.left + 90 || box.right > bounds.right - 90) problems.push('horizontal overflow');
      if (box.bottom > footer.top - 10) problems.push('footer collision');
      if (el.scrollWidth > el.clientWidth + 3) problems.push('text overflow');
      return problems.map(problem => ({ problem, text: el.textContent.slice(0,100) }));
    });
    const images = [...slide.querySelectorAll('img')].map(img => ({ loaded: img.complete && img.naturalWidth > 0, alt: img.alt }));
    return { slide: i + 1, title: slide.dataset.title || slide.querySelector('h1')?.textContent, issues, images };
  }));
  for (let i=0; i<count; i++) await slides.nth(i).screenshot({ path: path.join(qaDirectory, `slide-${String(i+1).padStart(2,'0')}.png`) });
  await page.pdf({ path: source.replace(/\.html$/, '.pdf'), width:'1920px', height:'1080px', printBackground:true, preferCSSPageSize:true });
  const result = { slides:count, checks, fonts:await page.evaluate(() => [...document.fonts].map(f=>({family:f.family,status:f.status}))) };
  await fs.writeFile(path.join(qaDirectory,'layout.json'), JSON.stringify(result,null,2));
  console.log(JSON.stringify({ slides: count, issues: checks.flatMap(s=>s.issues).length, images:checks.flatMap(s=>s.images), fonts:result.fonts }));
} finally {
  await browser.close();
}
