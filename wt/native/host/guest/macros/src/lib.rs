//! `#[guest]` on a function written `extern "win64" fn name(args) -> ret { .. }`.
//!
//! On x86-64 (the guest's code runs in the host's process under Rosetta) the function is
//! left as it is: its address is what the guest calls. Elsewhere the guest is translated
//! and calls a stub (`xh_guest`): the function is given the C convention, and beside it, in
//! a module of its own name, `marshal` takes its arguments out of the guest's registers,
//! calls it and puts the result back, and `ENTRY` is the function as the guest sees it.
//! `xh_guest::addr!(name)` (or `slot!(name)` in a static) is then the address to hand the
//! guest on either architecture.
//!
//! `#[guest(abi)]`: only the convention is changed (a function nested in another, a generic
//! one, or one only ever called by the host): no marshaller, so it cannot be handed to the
//! guest where the guest is translated.
//!
//! Written on `proc_macro` alone: the workspace builds offline and has no parser crate of
//! its own to lean on.

use proc_macro::{Delimiter, Group, Ident, Literal, Punct, Spacing, Span, TokenStream, TokenTree};

fn is_ident(t: &TokenTree, name: &str) -> bool {
    matches!(t, TokenTree::Ident(i) if i.to_string() == name)
}

fn is_punct(t: &TokenTree, c: char) -> bool {
    matches!(t, TokenTree::Punct(p) if p.as_char() == c)
}

fn error(message: &str) -> TokenStream {
    format!("compile_error!({message:?});").parse().unwrap()
}

/// The stream split at commas outside angle brackets (groups are single tokens already).
fn split_commas(stream: TokenStream) -> Vec<Vec<TokenTree>> {
    let (mut parts, mut now, mut depth, mut arrow) = (Vec::new(), Vec::new(), 0i32, false);
    for t in stream {
        match &t {
            TokenTree::Punct(p) if p.as_char() == '<' => depth += 1,
            // (The `>` of `->` closes nothing.)
            TokenTree::Punct(p) if p.as_char() == '>' && !arrow => depth -= 1,
            TokenTree::Punct(p) if p.as_char() == ',' && depth == 0 => {
                parts.push(std::mem::take(&mut now));
                arrow = false;
                continue;
            }
            _ => {}
        }
        arrow = matches!(&t, TokenTree::Punct(p) if p.as_char() == '-' && p.spacing() == Spacing::Joint);
        now.push(t);
    }
    if !now.is_empty() {
        parts.push(now);
    }
    parts
}

fn text(tokens: &[TokenTree]) -> String {
    tokens.iter().cloned().collect::<TokenStream>().to_string()
}

#[proc_macro_attribute]
pub fn guest(attr: TokenStream, item: TokenStream) -> TokenStream {
    let abi_only = match attr.to_string().as_str() {
        "" => false,
        "abi" => true,
        _ => return error("#[guest] takes nothing, or `abi`"),
    };
    let tokens: Vec<TokenTree> = item.clone().into_iter().collect();
    let Some(ext) = tokens.iter().position(|t| is_ident(t, "extern")) else {
        return error("#[guest] is for an `extern \"win64\" fn`");
    };
    if !matches!(tokens.get(ext + 1), Some(TokenTree::Literal(l)) if l.to_string() == "\"win64\"") {
        return error("#[guest] is for an `extern \"win64\" fn`");
    }
    let Some(func) = tokens
        .iter()
        .skip(ext)
        .position(|t| is_ident(t, "fn"))
        .map(|i| i + ext)
    else {
        return error("#[guest]: no `fn`");
    };
    let Some(TokenTree::Ident(name)) = tokens.get(func + 1) else {
        return error("#[guest]: no function name");
    };
    let name = name.to_string();
    let generic = tokens.get(func + 2).is_some_and(|t| is_punct(t, '<'));
    let Some(params_at) = tokens
        .iter()
        .skip(func)
        .position(|t| matches!(t, TokenTree::Group(g) if g.delimiter() == Delimiter::Parenthesis))
        .map(|i| i + func)
    else {
        return error("#[guest]: no parameter list");
    };
    let TokenTree::Group(params) = &tokens[params_at] else {
        unreachable!()
    };

    // The same item with the C convention.
    let mut native = tokens.clone();
    let mut c = Literal::string("C");
    c.set_span(tokens[ext + 1].span());
    native[ext + 1] = TokenTree::Literal(c);

    let x86: TokenStream = "#[cfg(target_arch = \"x86_64\")]".parse().unwrap();
    let other: TokenStream = "#[cfg(not(target_arch = \"x86_64\"))]".parse().unwrap();
    let mut out = TokenStream::new();
    out.extend(x86);
    out.extend(item);
    out.extend(other.clone());
    out.extend(native);
    if abi_only {
        return out;
    }
    if generic {
        return error(
            "#[guest]: a generic function has no one marshaller; use #[guest(abi)] and hand the guest a stub made by hand",
        );
    }

    // The marshaller: each parameter's type, in order.
    let mut types = Vec::new();
    for part in split_commas(params.stream()) {
        // (`name: Type`, `_: Type`, `mut name: Type`: the type follows the first lone colon.)
        let Some(colon) = part.iter().position(|t| matches!(t, TokenTree::Punct(p) if p.as_char() == ':' && p.spacing() == Spacing::Alone)) else {
            return error("#[guest]: a parameter without a type");
        };
        if part.get(colon + 1).is_some_and(|t| is_punct(t, ':')) {
            return error("#[guest]: cannot read this parameter");
        }
        types.push(text(&part[colon + 1..]));
    }
    // The result: what follows `->` up to the body (or nothing).
    let after = &tokens[params_at + 1..];
    let diverges = after.len() >= 3
        && is_punct(&after[0], '-')
        && is_punct(&after[1], '>')
        && is_punct(&after[2], '!');
    // The visibility: `pub`, with its restriction if it has one, before `unsafe`/`extern`.
    let mut visibility = String::new();
    for (i, t) in tokens[..ext].iter().enumerate() {
        if is_ident(t, "pub") {
            visibility = "pub".into();
            if let Some(TokenTree::Group(g)) = tokens.get(i + 1)
                && g.delimiter() == Delimiter::Parenthesis
                && i + 1 < ext
            {
                visibility += &g.to_string();
            }
        }
    }
    // (A restricted visibility names a path from the function's module: one module further
    // in, `pub(super)` is `pub(in super::super)`. `pub(crate)` and `pub` stand as they are.)
    let visibility = match visibility.as_str() {
        "" => "pub(super)".to_owned(),
        "pub(super)" => "pub(in super::super)".to_owned(),
        v => v.to_owned(),
    };
    let takes: String = (0..types.len())
        .map(|i| {
            format!(
                "let a{i} = unsafe {{ <{} as ::xh_guest::Arg>::take(frame, &mut slot) }};",
                types[i]
            )
        })
        .collect();
    let args: String = (0..types.len()).map(|i| format!("a{i},")).collect();
    let call = if diverges {
        format!("unsafe {{ super::{name}({args}) }}")
    } else {
        format!(
            "let result = unsafe {{ super::{name}({args}) }}; ::xh_guest::Ret::put(result, frame);"
        )
    };
    let module = format!(
        "#[cfg(not(target_arch = \"x86_64\"))]
        #[allow(non_snake_case, unused_imports, unused_unsafe, unused_mut, unused_variables, clippy::missing_safety_doc)]
        {visibility} mod {name} {{
            use super::*;
            /// The guest called this function: its arguments out of the frame, the result into it.
            {visibility} unsafe fn marshal(frame: &mut ::xh_guest::Frame) {{
                let mut slot = 0usize;
                {takes}
                {call}
            }}
            /// The function as the guest sees it: what `xh_guest::addr!` and `slot!` name.
            {visibility} static ENTRY: ::xh_guest::Entry = ::xh_guest::Entry::new(marshal, super::{name} as *const ());
        }}"
    );
    match module.parse::<TokenStream>() {
        Ok(module) => out.extend(module),
        Err(_) => {
            return error(
                "#[guest]: the marshaller does not parse (a parameter type this macro cannot print)",
            );
        }
    }
    let _ = (
        Group::new(Delimiter::None, TokenStream::new()),
        Ident::new("x", Span::call_site()),
        Punct::new(',', Spacing::Alone),
    );
    out
}
