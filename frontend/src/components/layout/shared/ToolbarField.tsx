/**
 * 编辑器工具条里的「名词 + 控件」字段。
 *
 * 只负责一件事：让"有值无名词"的控件（网格、默认长度）在**屏幕上**说出自己
 * 是什么。样式与时间轴工具条的 `网格:` / `BPM:` 逐字一致：`hs-type-muted`
 * + 冒号 + 4px 间距。
 */
import React from "react";
import { Flex } from "@radix-ui/themes";

export function ToolbarField({
    label,
    control,
    children,
}: {
    readonly label: string;
    readonly control: string;
    readonly children: React.ReactNode;
}) {
    return (
        <Flex align="center" gap="1" data-toolbar-control={control} style={{ flex: "0 0 auto" }}>
            <span className="hs-type-muted">{label}:</span>
            {children}
        </Flex>
    );
}
