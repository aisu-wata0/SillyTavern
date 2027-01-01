/** Makes the fake files of `page.mjs`. Node runs this in another thread, so the fakes themselves aren't here */
import fs from 'node:fs';

const ARA = new URL('../../public/scripts/ara/', import.meta.url);
const PUBLIC = new URL('../../public/', import.meta.url);

/** What the files of `ara` import from each file. A fake must export all of it, also what a test doesn't use */
const names = new Map();
for (const file of fs.readdirSync(ARA)) {
    const text = fs.readFileSync(new URL(file, ARA), 'utf8');
    for (const [, list, from] of text.matchAll(/^(?:import|export) \{([^}]*)\} from '(\.[^']*)'/gm)) {
        const url = new URL(from, new URL(file, ARA)).href;
        names.set(url, new Set([...names.get(url) ?? [], ...list.split(',').map(name => name.trim().split(' as ')[0]).filter(Boolean)]));
    }
}

const pathGet = (url) => url.replace(PUBLIC.href, '').replace(/^scripts\//, '').replace(/\?.*$/, '');

export function resolve(specifier, context, next) {
    const page = /\?(page=.*)$/.exec(context.parentURL ?? '')?.[1];
    if (!page || !specifier.startsWith('.')) {
        return next(specifier, context);
    }
    const url = new URL(specifier, context.parentURL);
    url.search = page;
    return { url: url.href, format: 'module', shortCircuit: true };
}

export function load(url, context, next) {
    const { search, searchParams } = new URL(url);
    const id = searchParams.get('page');
    if (!search || !id) {
        return next(url, context);
    }
    const path = pathGet(url);
    const isFake = !path.startsWith('ara/') || searchParams.get('fakes').split(',').includes(path);
    if (!isFake) {
        return { format: 'module', source: fs.readFileSync(new URL(path, new URL('scripts/', PUBLIC)), 'utf8'), shortCircuit: true };
    }
    const exported = [...names.get(new URL(url.replace(/\?.*$/, '')).href) ?? []];
    return {
        format: 'module', shortCircuit: true,
        source: `const fake = globalThis.__araPages.get('${id}')[${JSON.stringify(path)}] ?? {};\nexport const { ${exported.join(', ')} } = fake;\nexport default fake.default;`,
    };
}
