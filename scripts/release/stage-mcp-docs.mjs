#!/usr/bin/env node
// Stage (or verify) the user-facing MCP documentation bundle described by mcp-docs.json.
//
// The manifest is the single source of truth: every packaging path (Windows installer/portable,
// Linux AppImage/deb/rpm, macOS app/pkg, plug-in resources) copies the same tree. The helper
// refuses missing sources, destination traversal, duplicate/overlapping destinations and
// incomplete output so a build cannot silently ship a partial docs bundle.
//
// Usage:
//   node scripts/release/stage-mcp-docs.mjs --out <dir>
//   node scripts/release/stage-mcp-docs.mjs --check <dir>
//
// Options:
//   --manifest <file>  override the manifest path (default: sibling mcp-docs.json)
//   --quiet            suppress the success summary

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, "..", "..");
const DEFAULT_MANIFEST = path.join(HERE, "mcp-docs.json");

class BundleError extends Error {}

function fail(message) {
    throw new BundleError(message);
}

function parseArgs(argv) {
    const options = { manifest: DEFAULT_MANIFEST, out: null, check: null, quiet: false };
    for (let i = 0; i < argv.length; i += 1) {
        const arg = argv[i];
        if (arg === "--out" || arg === "--check" || arg === "--manifest") {
            const value = argv[i + 1];
            if (!value || value.startsWith("--")) fail(`${arg} requires a directory or file path`);
            i += 1;
            if (arg === "--out") options.out = value;
            else if (arg === "--check") options.check = value;
            else options.manifest = value;
        } else if (arg === "--quiet") {
            options.quiet = true;
        } else if (arg === "-h" || arg === "--help") {
            process.stdout.write(
                "Usage: node scripts/release/stage-mcp-docs.mjs --out <dir> | --check <dir> [--manifest <file>] [--quiet]\n",
            );
            process.exit(0);
        } else {
            fail(`unknown option: ${arg}`);
        }
    }
    if ((options.out === null) === (options.check === null)) {
        fail("pass exactly one of --out <dir> or --check <dir>");
    }
    return options;
}

function normalizeRelative(value, field) {
    if (typeof value !== "string" || !value.trim()) fail(`${field} must be a non-empty string`);
    const normalized = value.replace(/\\/g, "/").replace(/^\.\//, "").replace(/\/+$/, "");
    if (!normalized) fail(`${field} must not be empty`);
    if (path.posix.isAbsolute(normalized) || /^[A-Za-z]:/.test(normalized)) {
        fail(`${field} must be relative: ${value}`);
    }
    const parts = normalized.split("/");
    if (parts.some((part) => part === "" || part === "." || part === "..")) {
        fail(`${field} escapes its root: ${value}`);
    }
    return parts.join("/");
}

function loadManifest(file) {
    let raw;
    try {
        raw = fs.readFileSync(file, "utf8");
    } catch (error) {
        fail(`cannot read manifest ${file}: ${error.message}`);
    }
    let manifest;
    try {
        manifest = JSON.parse(raw);
    } catch (error) {
        fail(`manifest ${file} is not valid JSON: ${error.message}`);
    }
    if (!manifest || typeof manifest !== "object" || !Array.isArray(manifest.items)) {
        fail(`manifest ${file} has no items array`);
    }
    if (!Array.isArray(manifest.required_files) || manifest.required_files.length === 0) {
        fail(`manifest ${file} has no required_files array`);
    }

    const items = manifest.items.map((item, index) => {
        if (!item || typeof item !== "object") fail(`items[${index}] must be an object`);
        return {
            source: normalizeRelative(item.source, `items[${index}].source`),
            destination: normalizeRelative(item.destination, `items[${index}].destination`),
        };
    });

    const seenDestinations = new Map();
    for (const item of items) {
        const key = item.destination.toLowerCase();
        if (seenDestinations.has(key)) {
            fail(
                `duplicate destination ${item.destination} (also from ${seenDestinations.get(key)})`,
            );
        }
        seenDestinations.set(key, item.destination);
    }

    const sorted = [...items].sort((a, b) => a.destination.localeCompare(b.destination));
    for (let i = 1; i < sorted.length; i += 1) {
        const previous = sorted[i - 1].destination.toLowerCase();
        const current = sorted[i].destination.toLowerCase();
        if (current.startsWith(`${previous}/`)) {
            fail(
                `overlapping destinations: ${sorted[i - 1].destination} and ${sorted[i].destination}`,
            );
        }
    }

    const requiredFiles = manifest.required_files.map((entry, index) =>
        normalizeRelative(entry, `required_files[${index}]`),
    );
    for (const required of requiredFiles) {
        const covered = items.some(
            (item) => required === item.destination || required.startsWith(`${item.destination}/`),
        );
        if (!covered) fail(`required file ${required} is not covered by any manifest destination`);
    }

    for (const item of items) {
        const source = path.resolve(REPO_ROOT, item.source);
        if (!isInside(REPO_ROOT, source)) fail(`source escapes the repository: ${item.source}`);
        let stat;
        try {
            stat = fs.statSync(source);
        } catch {
            fail(`manifest source is missing: ${item.source}`);
        }
        if (!stat.isFile() && !stat.isDirectory()) {
            fail(`manifest source is neither a file nor a directory: ${item.source}`);
        }
        item.sourcePath = source;
        item.sourceIsDirectory = stat.isDirectory();
    }

    return { items, requiredFiles };
}

function isInside(root, candidate) {
    const relative = path.relative(root, candidate);
    return relative === "" || (!relative.startsWith("..") && !path.isAbsolute(relative));
}

function destinationPath(root, destination) {
    const resolvedRoot = path.resolve(root);
    const destinationPath = path.resolve(resolvedRoot, destination);
    if (!isInside(resolvedRoot, destinationPath)) {
        fail(`destination escapes output directory: ${destination}`);
    }
    return destinationPath;
}

function listFiles(root) {
    const files = [];
    const pending = [root];
    while (pending.length > 0) {
        const current = pending.pop();
        for (const entry of fs.readdirSync(current, { withFileTypes: true })) {
            const full = path.join(current, entry.name);
            if (entry.isDirectory()) pending.push(full);
            else if (entry.isFile()) files.push(full);
        }
    }
    return files;
}

function checkBundle(root, manifest, { quiet = false } = {}) {
    const resolvedRoot = path.resolve(root);
    let stat;
    try {
        stat = fs.statSync(resolvedRoot);
    } catch {
        fail(`bundle root does not exist: ${resolvedRoot}`);
    }
    if (!stat.isDirectory()) fail(`bundle root is not a directory: ${resolvedRoot}`);

    for (const item of manifest.items) {
        const candidate = destinationPath(resolvedRoot, item.destination);
        let candidateStat;
        try {
            candidateStat = fs.statSync(candidate);
        } catch {
            fail(
                `missing staged ${item.sourceIsDirectory ? "directory" : "file"}: ${item.destination}`,
            );
        }
        if (item.sourceIsDirectory && !candidateStat.isDirectory()) {
            fail(`staged destination is not a directory: ${item.destination}`);
        }
        if (!item.sourceIsDirectory && !candidateStat.isFile()) {
            fail(`staged destination is not a file: ${item.destination}`);
        }
    }
    for (const required of manifest.requiredFiles) {
        const candidate = destinationPath(resolvedRoot, required);
        if (!fs.existsSync(candidate) || !fs.statSync(candidate).isFile()) {
            fail(`required MCP doc file is missing: ${required}`);
        }
    }
    if (!quiet) {
        const files = listFiles(resolvedRoot);
        process.stdout.write(
            `[stage-mcp-docs] verified ${manifest.items.length} item(s), ${manifest.requiredFiles.length} required file(s), ${files.length} file(s) under ${resolvedRoot}\n`,
        );
    }
}

function stageBundle(outDir, manifest, { quiet = false } = {}) {
    const resolvedOut = path.resolve(outDir);
    fs.mkdirSync(resolvedOut, { recursive: true });

    for (const item of manifest.items) {
        const target = destinationPath(resolvedOut, item.destination);
        fs.rmSync(target, { recursive: true, force: true });
        if (item.sourceIsDirectory) {
            fs.mkdirSync(path.dirname(target), { recursive: true });
            fs.cpSync(item.sourcePath, target, { recursive: true, dereference: true });
        } else {
            fs.mkdirSync(path.dirname(target), { recursive: true });
            fs.copyFileSync(item.sourcePath, target);
        }
    }

    checkBundle(resolvedOut, manifest, { quiet: true });
    if (!quiet) {
        const files = manifest.items.flatMap((item) => {
            const target = destinationPath(resolvedOut, item.destination);
            return item.sourceIsDirectory ? listFiles(target) : [target];
        });
        const bytes = files.reduce((total, file) => total + fs.statSync(file).size, 0);
        process.stdout.write(
            `[stage-mcp-docs] staged ${files.length} file(s), ${bytes} byte(s) into ${resolvedOut}\n`,
        );
    }
}

function main() {
    const options = parseArgs(process.argv.slice(2));
    const manifest = loadManifest(path.resolve(options.manifest));
    if (options.out !== null) {
        stageBundle(options.out, manifest, { quiet: options.quiet });
    } else {
        checkBundle(options.check, manifest, { quiet: options.quiet });
    }
}

try {
    main();
} catch (error) {
    if (error instanceof BundleError) {
        process.stderr.write(`[stage-mcp-docs] ERROR: ${error.message}\n`);
        process.exit(1);
    }
    throw error;
}
