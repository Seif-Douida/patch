import { opensWhen } from "@/lib/alertRules";
import type { AlertRule } from "@/lib/types";

import { TableView } from "./TableView";

export function AlertRulesTable({ rules }: { rules: AlertRule[] }) {
  return (
    <TableView summary="Show the alert rules" caption="Alert rules">
      <thead>
        <tr>
          <th scope="col">Alert</th>
          <th scope="col">Opens when</th>
          <th scope="col">Technically</th>
        </tr>
      </thead>
      <tbody>
        {rules.map((rule) => (
          <tr key={rule.id}>
            <td>{rule.title}</td>
            <td>{opensWhen(rule)}</td>
            <td>{rule.meaning}</td>
          </tr>
        ))}
      </tbody>
    </TableView>
  );
}
